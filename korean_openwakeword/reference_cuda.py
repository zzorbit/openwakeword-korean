"""Qualified GPU engines for the pinned Qwen VoiceDesign runtime."""

from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from inspect import unwrap
from threading import RLock
from types import FunctionType
from weakref import proxy


_STATIC_CACHE_TOKENS = 512
_STATIC_VERSION = "0.2.6"
_PREDICTOR_WIDTHS = (4, 5)
_TALKER_SAMPLING = ("do_sample", "top_k", "top_p", "temperature", "repetition_penalty")
_PREDICTOR_SAMPLING = {"subtalker_dosample": True, "subtalker_top_k": 50,
                      "subtalker_top_p": 1.0, "subtalker_temperature": .9}
_GENERATION_OPTIONS = {*_TALKER_SAMPLING, *_PREDICTOR_SAMPLING, "max_new_tokens", "min_new_tokens",
                       "non_streaming_mode", "eos_token_id"}
_MISSING = object()


class ReferenceEngineUnavailable(RuntimeError):
    """An optional reference engine cannot serve the current qualified request."""


class _ResidentEngines:
    def __init__(self):
        self.lock = RLock()
        self.predictors = {}
        self.static = None


def _engines(model):
    return vars(model).setdefault("_koww_reference_cuda", _ResidentEngines())


def reference_cuda_supported(model):
    """Recognize the versioned NVIDIA 12 Hz VoiceDesign BF16 runtime."""
    device = getattr(model, "device", None)
    if (getattr(device, "type", None) != "cuda"
            or type(model).__module__ != "qwen_tts.inference.qwen3_tts_model"):
        return False
    import torch
    from .tts import _qwen_audio_token_limit

    if (str(torch.__version__) != "2.8.0+cu128" or torch.version.cuda != "12.8" or torch.version.hip is not None
            or not torch.cuda.is_available()):
        return False
    try:
        if getattr(model.model, "tts_model_type", None) != "voice_design" or _qwen_audio_token_limit(model, 3, 1) != 3:
            return False
        talker = model.model.talker
        with torch.cuda.device(device):
            return (torch.cuda.is_bf16_supported(including_emulation=False)
                    and next(talker.parameters()).dtype == torch.bfloat16
                    and next(talker.code_predictor.parameters()).dtype == torch.bfloat16
                    and talker.config.num_code_groups == 16)
    except (AttributeError, RuntimeError, StopIteration):
        return False


def static_decoder_available():
    """Checking installation does not import the optional decoder."""
    try:
        return version("faster-qwen3-tts") == _STATIC_VERSION and find_spec("faster_qwen3_tts") is not None
    except (ImportError, PackageNotFoundError, ValueError):
        return False


@contextmanager
def _graph_errors(torch):
    from .tts_runtime import _cuda_out_of_memory

    try:
        yield
    except ValueError as error:
        if str(error) in {"Unqualified predictor sampling controls", "Unexpected predictor graph batch or token shape",
                          "Exact predictor needs full attention", "Graph capacity exceeded"}:
            raise ReferenceEngineUnavailable(str(error)) from error
        raise
    except RuntimeError as error:
        if not _cuda_out_of_memory(torch.cuda, error) and any(fragment in str(error).lower() for fragment in (
            "operation not permitted when stream is capturing", "cudaerrorstreamcaptureunsupported",
            "operation failed due to a previous error during capture", "cuda graph capture is not supported",
        )):
            raise ReferenceEngineUnavailable("CUDA graph capture is unavailable on this runtime") from error
        raise


@contextmanager
def predictor_engine(model, batch_size):
    """Temporarily install the exact predictor graph and reuse it for this width."""
    if batch_size not in _PREDICTOR_WIDTHS or not reference_cuda_supported(model):
        raise ReferenceEngineUnavailable("The exact reference predictor graph does not support this model or batch width")
    import torch
    from .tts_cuda_graph import enable_predictor_graph

    engines = _engines(model)
    predictor = model.model.talker.code_predictor
    with engines.lock, _graph_errors(torch):
        previous = vars(predictor).get("generate", _MISSING)
        try:
            if batch_size not in engines.predictors:
                # Capture uses the same generators as eager decoding. Leave the
                # caller's seeded schedule unchanged when a width is first seen.
                with torch.cuda.device(model.device), torch.random.fork_rng(devices=[model.device]), torch.inference_mode():
                    enable_predictor_graph(model, exact_shapes=True, batch_size=batch_size)
                engines.predictors[batch_size] = predictor.generate
            else:
                predictor.generate = engines.predictors[batch_size]
            yield
        except BaseException:
            engines.predictors.pop(batch_size, None)
            raise
        finally:
            if previous is _MISSING:
                vars(predictor).pop("generate", None)
            else:
                predictor.generate = previous


def _new_static_decoder(model, torch):
    try:
        from faster_qwen3_tts import FasterQwen3TTS
        from faster_qwen3_tts.predictor_graph import PredictorGraph
        from faster_qwen3_tts.talker_graph import TalkerGraph
    except ImportError as error:
        raise ReferenceEngineUnavailable("The optional VoiceDesign decoder could not be imported") from error

    talker = model.model.talker
    predictor = talker.code_predictor
    device = model.device
    predictor_graph = PredictorGraph(predictor, predictor.model.config, talker.config.hidden_size,
        device=device, dtype=torch.bfloat16, do_sample=True, top_k=50, top_p=1.0, temperature=.9)
    talker_graph = TalkerGraph(talker.model, talker.config, device=device, dtype=torch.bfloat16,
                               max_seq_len=_STATIC_CACHE_TOKENS)
    # The resident model owns these graphs. A reference from the wrapper back
    # to its owner would keep the GPU allocation alive after both are released.
    return FasterQwen3TTS(proxy(model), predictor_graph, talker_graph, device=device, dtype=torch.bfloat16,
                          max_seq_len=_STATIC_CACHE_TOKENS)


def _static_options(model, settings, token_limit):
    configured_eos = model.model.config.talker_config.codec_eos_token_id
    if (type(token_limit) is not int or not 3 <= token_limit < _STATIC_CACHE_TOKENS
            or set(settings).difference(_GENERATION_OPTIONS) or settings.get("min_new_tokens", 2) != 2
            or settings.get("non_streaming_mode", True) is not True
            or settings.get("eos_token_id") not in (None, configured_eos)):
        raise ReferenceEngineUnavailable("The static reference decoder does not support these generation options")
    merged = model._merge_generate_kwargs(**dict(settings, max_new_tokens=token_limit))
    if any(merged.get(key) != expected for key, expected in _PREDICTOR_SAMPLING.items()):
        raise ReferenceEngineUnavailable("The static reference decoder requires the qualified codebook sampling settings")
    return {key: merged[key] for key in _TALKER_SAMPLING}


def _observed_decode():
    """Observe only this invocation's outer samples from Faster Qwen 0.2.6."""
    from faster_qwen3_tts import generate

    original = unwrap(generate.fast_generate)
    observed = []

    def sample(*args, **kwargs):
        token = generate.sample_logits(*args, **kwargs)
        observed[:] = [token]
        return token

    # The pinned loop uses a module-level sampling function. Give this call a
    # private binding so another decoder cannot change its EOS evidence.
    decode = FunctionType(original.__code__, {**original.__globals__, "sample_logits": sample},
                          original.__name__, original.__defaults__, original.__closure__)
    decode.__kwdefaults__ = original.__kwdefaults__
    return decode, observed


def _termination(observed, steps, eos_id, token_limit):
    # The prefill samples the first token. Each audible codec frame then
    # samples the next token, including the final EOS if one was produced.
    if len(observed) != 1 or type(steps) is not int or not 0 <= steps < token_limit:
        raise ReferenceEngineUnavailable("The static reference decoder did not expose valid termination evidence")
    count = steps + 1
    eos = int(observed[0].item()) == eos_id
    return {"termination": "eos" if eos else "token_limit" if count == token_limit else "without_eos",
            "generated_tokens": count, "token_limit": token_limit}


def static_decode(model, text, instruction, settings, token_limit):
    """Generate one VoiceDesign candidate and return evidence from the observed EOS."""
    if not static_decoder_available() or not reference_cuda_supported(model):
        raise ReferenceEngineUnavailable("The pinned static VoiceDesign decoder is unavailable")
    import torch

    sampling = _static_options(model, settings, token_limit)
    engines = _engines(model)
    talker = model.model.talker
    device = model.device
    with engines.lock, _graph_errors(torch), torch.cuda.device(device), torch.inference_mode():
        previous_rope = talker.rope_deltas
        try:
            with torch.random.fork_rng(devices=[device]):
                engine = engines.static if engines.static is not None else _new_static_decoder(model, torch)
                model._validate_languages(["Korean"])
                inputs = model._tokenize_texts([model._build_assistant_text(text)])
                instructions = [model._tokenize_texts([model._build_instruct_text(instruction)])[0] if instruction else None]
                # Use Faster Qwen 0.2.6's VoiceDesign input construction and
                # validate the resulting length before capturing a graph.
                embeds, attention, trailing, padding = engine._build_talker_inputs_local(
                    m=model.model, input_ids=inputs, ref_ids=[None], voice_clone_prompt=None,
                    languages=["Korean"], speakers=[None], non_streaming_mode=True, instruct_ids=instructions)
                if embeds.shape[1] + token_limit > _STATIC_CACHE_TOKENS:
                    raise ReferenceEngineUnavailable("The VoiceDesign prompt exceeds the qualified static cache capacity")
                engine._warmup(embeds.shape[1])
            talker.rope_deltas = None
            config = model.model.config.talker_config
            decode, observed = _observed_decode()
            codes, timing = decode(talker=talker, talker_input_embeds=embeds, attention_mask=attention,
                trailing_text_hiddens=trailing, tts_pad_embed=padding, config=config,
                predictor_graph=engine.predictor_graph, talker_graph=engine.talker_graph,
                max_new_tokens=token_limit - 1, min_new_tokens=2, **sampling)
            steps = timing.get("steps")
            stop = _termination(observed, steps, config.codec_eos_token_id, token_limit)
            if codes is None or codes.shape[0] != steps:
                raise ReferenceEngineUnavailable("The static reference decoder returned no complete codec frames")
            waves, rate = model.model.speech_tokenizer.decode({"audio_codes": codes.unsqueeze(0)})
            engines.static = engine
            return [wave.flatten().cpu().numpy() if isinstance(wave, torch.Tensor) else wave.flatten()
                    for wave in waves], rate, stop
        except BaseException:
            engines.static = None
            raise
        finally:
            talker.rope_deltas = previous_rope
