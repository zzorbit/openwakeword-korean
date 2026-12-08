# 구현 기능과 확인 방법

설치와 전체 검사 명령은 [README](README.md), 이번 리팩토링의 검증 결과는 [PLANS](PLANS.md)에 있습니다. 아래의 Python 테스트 경로는 소스 배포본에 포함됩니다.

| 기능 | 진입점과 처리 흐름 | 확인 방법 |
| --- | --- | --- |
| 설치 확인 및 자료 카탈로그 | `koww check`(`doctor`)는 의존성·장치 상태를 표시합니다. `koww datasets`는 자료 출처·버전·이용 조건 목록을 출력합니다. CLI 인자는 `cli.py`에서 처리합니다. | `koww --help`, `koww check`, `koww datasets`, `tests/test_korean_library_public_cli.py` |
| PC 웹 화면 | Studio, 음원 검수·미리 듣기, 평가 결과와 마이크 시험은 공통 안내와 화면 유형별 배치를 사용합니다. 1024 CSS px 이하에서는 PC 접속 안내만 표시합니다. | 브라우저에서 1024px와 1025px를 오가며 안내와 본문 전환을 확인합니다. 세부 기준은 [웹 레이아웃](docs/WEB_LAYOUT.md)에 있습니다. |
| 새 호출어와 작업 재개 | `koww web` → `studio.py`의 로컬 HTTP 및 `StudioManager` → `studio_worker.py` → `studio_steps.py`의 단계 실행. 세부 설정의 최대 발음 길이로 해당 모델의 특징 프레임과 감지 준비 시간을 정할 수 있습니다. 학습 규모는 Studio에서 선택합니다. 실행할 때 저장 설정, 단계 계획, 완료 근거와 작업 소유권을 확인합니다. | 브라우저에서 호출어 및 작업 규모를 선택해 준비 자료 화면을 열거나, `tests/test_korean_library_training_context.py`, `tests/test_korean_library_navigation_checkpoint.py`, `tests/check_chapter_ready.cjs` 실행 |
| 공개 자료 준비와 연결 | `studio_data.py`와 `material_downloads.py`가 고정 자료를 계획하고 `downloads.py`가 전송·이어받기·무결성 검사를 수행합니다. 새 시험 모델은 한국어 비호출 500시간과 고정 YODAS2 묶음을 사용합니다. `evaluation_materials.py`는 FSD50K 출처와 해시를 확인하고, 원본·구간·변환 조건이 일치하는 공통 평가 WAV를 검증해 재사용합니다. `preparation.py`와 `material_policy.py`가 변환·심사·자료 연결 근거를 보관합니다. | `tests/test_korean_library_automatic_sources.py`, `tests/test_korean_library_download_checkpoint.py`, `tests/test_korean_library_material_download_queue.py`, `tests/test_korean_library_evaluation_materials.py` |
| 기준 목소리와 발음 검수 | `reference_candidates.py`가 후보를 관리하고 `reference_cuda.py`의 코드 예측 그래프 또는 정적 디코더 선택을 `dispatch.json`에 연결합니다. `pilot.py`의 사전 검수 후 `tts.py`와 `hard_tts.py`가 호출어와 유사어를 생성합니다. Studio의 CUDA 합성 전환 이유는 작업별 `tts-execution.json`과 결과 해시로 확인합니다. 프로젝트의 `runtime/tts_execution.json`에는 가장 최근 런타임이 기록됩니다. | `tests/test_korean_library_reference_candidates.py`, `tests/test_reference_candidate_manager.py`, `tests/test_korean_library_tts_journal.py`, `tests/test_korean_library_tts_runtime.py` |
| 유사어 없이 학습 | 유사어 입력을 모두 비운 채 **다음**을 누르면 Studio가 빈 목록을 저장합니다. 유사어 음성 준비 단계를 건너뛰고 일반 비호출·한국어 비호출·호출어의 세 자료 풀로 특징을 추출해 학습합니다. | `tests/test_korean_library_navigation_checkpoint.py`, `tests/test_korean_library_studio_steps.py`, `tests/check_story_ui.cjs` |
| 증강·특징 추출 및 모델 학습 | `features.py`가 호출어의 동일한 원본 구간을 여러 증강 회차에서 재사용할 수 있습니다. `train.py`는 검증된 고정 모양의 순전파·역전파를 CUDA 그래프로 실행합니다. 프레임이 긴 모델은 공개 16프레임 자료와 해당 모델의 긴 특징을 공통 분류기로 학습합니다. 학습 영수증의 `step_execution`에 실행 근거를 남기고 `bundle.py`가 모델과 해시를 묶습니다. | `tests/test_korean_library_regressions.py`, `tests/test_korean_library_studio_steps.py`, `tests/test_korean_library.py`의 실제 소규모 학습·재개 |
| 공통·개발 평가와 감지 기준 추천 | `paired.py`가 평가 입력을 구성합니다. `evaluate.py`는 장치·입력과 재개 기록을 확인합니다. Studio CUDA 경로의 `gpu_evaluation.py`는 장시간 음원 하나가 남는 구간의 임베딩을 묶어 계산할 수 있고 선택 이유를 `dispatch_audit`에 저장합니다. `calibration.py`는 저장 점수로 같은 감지 기준을 비교하고 32건씩 기록해 재개할 수 있게 합니다. | `koww demo --output storage/demo`, `tests/test_korean_library_evaluation_backend.py`, `tests/test_korean_library_gpu_evaluation.py`, `tests/test_korean_library_calibration_integration.py` |
| 독립 Final 검증 | `bundle.freeze`는 개발 평가의 모델·채택 판정·입력을 묶어 잠급니다. `final_integrity.py`는 Final의 출처·분할·알려진 동일 PCM의 중복을 검사합니다. 실제 Final은 별도로 확보한 독립 입력과 검증 기록을 사용합니다. | `tests/test_korean_library_selection.py`, `tests/test_korean_library_independent_final.py` |
| 동봉 모델과 Python 추론 API | `koww sample`은 동봉 모델 파일을 확인합니다. `koww infer`와 `WakeWordDetector.predict_file`은 WAV를 순서대로 읽고 ONNX 점수로 감지 이벤트를 만듭니다. `create_project`, `load_project`, `save_configuration`, `workload_summary`, `sample_bundle`도 공개 Python API입니다. | `koww sample`, `koww infer --audio <16kHz 모노 PCM16 WAV>`, `tests/test_korean_library.py`, `tests/test_korean_library_public_cli.py` |
| 결과 사이트와 마이크 시험 | `site.py`와 `paged_site.py`가 결과를 내보냅니다. Studio는 기존 채점 WAV를 해시로 검증한 뒤 재생하고, 휴대용 내보내기는 WAV를 복사해 결과물에 함께 둡니다. `koww mic`는 `microphone.py`에서 순서가 있는 80ms PCM 프레임과 세션 메모리를 사용합니다. | `tests/test_studio_result_audio_references.py`, `tests/test_korean_library_microphone.py`, `tests/check_results_paged_ui.cjs`, `tests/check_microphone_ui.cjs` |

## 실행 환경과 모듈 경계

- 일반 추론은 SoundFile로 입력을 읽고, openWakeWord 프런트엔드와 ONNX Runtime으로 프레임을 계산합니다. `events.py`가 임계값·연속 감지·워밍업·재감지 간격을 적용합니다. CLI는 선택한 명령의 모듈을 그때 불러옵니다.
- PyTorch와 ONNX 내보내기는 학습 경로에서, Qwen 및 TorchAudio는 음성 생성 경로에서 사용합니다. CUDA 평가는 별도의 ONNX Runtime GPU 환경에서 실행 장치를 확인합니다.
- Studio는 화면 탐색, 작업 소유권과 상태 파일을 관리합니다. 새 작업은 NVIDIA GPU에서 음성을 생성하고 특징을 추출해 학습과 공통 평가를 실행합니다. 학습 기록에는 가용 VRAM과 학습 자료 캐시의 선택 근거가 남습니다. 로컬 마이크는 실시간 프레임을 별도 세션 메모리에 둡니다.

## 호환성 경계

- Studio의 단계별 계산 계약은 이어서 쓰는 설정·파일·작업 기록의 해시를 확인합니다. UI와 작업 관리 코드에는 별도 변경 식별자가 있으며, 계산 호환성은 검증 근거로 판단합니다.
- 과거 자동 준비 정책의 자료 배치, 검수 및 TTS 저널, 한 멤버를 평균으로 표시한 번들, 이전 평가 기록은 호환 테스트를 유지합니다. 배포용 동봉 모델의 해시와 기존 평가 기록은 그 모델을 검증하는 근거입니다.
- `koww demo`는 동봉 모델의 작은 개발 평가입니다. 실제 학습 규모에 필요한 자료량과 성능 기준은 [학습 계획](plan.md)과 [검수 기록](docs/VALIDATION.md)에 있습니다.
