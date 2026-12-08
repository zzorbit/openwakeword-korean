# 저장소 리팩토링 계획

이 문서는 저장소 구조와 동작을 점검하는 작업 기록입니다. 학습 자료 설계, 실험 목표와 완료 기준은 [학습 계획](plan.md)에 있습니다.

## 진행 중인 Studio의 유사어 생략 호환성

1. 공개 `main`과 실제 사용 중인 환경을 대조했습니다. 이전 검사에서는 Python 2,990개와 브라우저 계약 10개를 통과했지만, 실제 환경의 완료 작업 두 건 중 한 건이 한국어 호출과 일반·한국어 비호출만 사용하는 100/0 배치입니다. 공개 소스의 배치 검사에는 이 형식이 빠져 있습니다.
2. 빈 유사어 목록을 명시적으로 저장하는 흐름, 설정을 검증한 뒤 단계 계획을 바꾸는 처리, 특징·학습·평가에서 100/0 배치를 읽는 경로를 합칩니다.
3. 새 작업의 유사어 포함·생략과 저장 단계 계약의 이관을 격리 환경에서 검증한 뒤 공개 `main`에 병합합니다.

- 합성 자료로 세 개·네 개 풀을 각각 특징 추출, 모델 세 개 학습, ONNX 패키징, 평가 17건과 결과 사이트까지 실행했습니다. 브라우저에서는 빈 목록을 명시적으로 제출한 뒤 특징 추출 화면이 다음 시작 입력을 기다리는 것을 확인했습니다.
- 기존 `10101b8`의 저장 단계 계약을 원본 줄바꿈 및 LF·CRLF 체크아웃으로 대조했습니다. 명시적 업데이트를 적용할 때 설정·계획·완료 결과를 유지하고 계약이 변경된 기록을 거부합니다.

## 로컬 학습 환경과 공개 브랜치 통합

1. 검증한 Studio 소스 `1893aa5`와 공개 `main`의 `36b27e1`을 대조합니다. 로컬 기준선은 Python 2,911개 통과·7개 생략, 화면 계약 10개 및 wheel·sdist 빌드입니다. 공개 기준선의 전체 검사 2,941개가 통과했고 7개가 생략됐습니다. 실패 8개와 오류 2개는 공개 변경 전후에서 동일하게 재현됐습니다.
2. GPU 최적화와 PC 웹을 기준으로 긴 호출어의 가변 프레임 처리, 시험 모델 한국어 자료의 단계별 다운로드, 기존 저장 단계 계약을 통합합니다. 현재 화면으로 연결되는 저장 결과와 웹 API도 확인합니다.
3. 가변·고정 프레임 처리와 자료 준비 테스트, 완료 기록 읽기 검증, 브라우저 검사, 전체 테스트와 배포 빌드를 실행합니다. 검증한 소스를 공개 `main` 및 현재 설치 환경에 반영합니다.

- 새 시험 모델은 고정 YODAS2 묶음과 한국어 비호출 500시간을 사용합니다. 저장한 목표량과 완료된 자료 기록을 읽어 재사용합니다. 자료 준비·이어받기 검사 168개와 Studio 다운로드·진행률 회귀 검사 52개를 통과했습니다. 조건부 자료 목표 변경과 중단된 다운로드의 파일 잠금 복구도 검사했습니다.
- RTX 4090에서 같은 음원으로 16·31프레임 특징을 생성했습니다. 두 모양에서 입력 순서를 바꾸어도 특징의 비트는 일치했습니다. 혼합 프레임 입력으로 모델 3개를 각각 한 번 갱신하고, 31프레임 ONNX 묶음을 만든 뒤 CUDA로 유한한 점수를 계산했습니다. 이 표본은 처리 경로의 기능 검증에 사용했습니다.
- Chrome에서 PC 경계인 1024px와 1025px를 포함해 9개 경로와 7개 삽입 화면을 확인했습니다. 이전에 완료한 실제 작업 3건의 상태·설정·평가 파일을 읽었고, 결과와 기존 해시가 일치했습니다.

## 미사용 코드와 생성 산출물 정리

| 순서 | 확인할 내용 |
| --- | --- |
| 1 | 수정 전 소스를 별도 폴더에 보존합니다. Python 검사, 브라우저 계약, 배포 빌드와 동봉 모델의 로딩·추론 결과를 기록합니다. |
| 2 | 코드·화면·패키징·문서·테스트와 데이터 로더에서 삭제 후보의 참조를 검색합니다. 공개 인터페이스와 저장 기록을 검증하는 호환 경로를 확인합니다. |
| 3 | 사용처가 없는 보조 코드와 재생성 가능한 빌드 산출물을 정리합니다. 현재 실행 경로에 맞게 주석과 사용 문서를 고칩니다. |
| 4 | 수정 전후 공개 CLI·자료 로더·Studio 단계 계약과 완료 기록을 대조합니다. 참조 검색, 기능별 검사, 전체 검사 및 격리 패키지 빌드를 실행합니다. |

이전 전체 검증에서는 Python 2,911개 통과·7개 생략, 브라우저 계약 10개 통과 및 wheel·sdist 빌드를 기록했습니다. 이번 수정 전 검증은 `storage/checks/20261203-221041-512-legacy-cleanup/`에서 별도로 수행합니다. 이 검증에는 GPU 학습이나 원본 다운로드가 필요하지 않습니다.

- 현재 작업 트리의 파일 399개를 이전 배포 소스 목록과 대조했습니다. 이전 검사 이후 코드·자원·테스트는 일치했고 계획 기록만 달랐습니다. 현재 소스로 다시 시작한 수정 전 검사에서 자료 준비·MIT RIR 관련 검사 100개와 브라우저 계약 10개가 통과했습니다. 근거는 `before-inventory.json`, `mit-adapter-before/pytest.xml`, `before-browser/summary.json`입니다.
- MIT RIR은 자동·기존 준비 단계가 모두 `MaterialDownloads.prepare`와 `_mit_download_plan`을 통해 받습니다. 테스트에서만 호출하던 단독 다운로드 어댑터를 정리하고 실제 자료 준비 단계에서 같은 검증을 수행합니다. 이전 배포 문서가 직접 호출을 안내한 `download_dataset`과, 저장된 고정 자료 승인에 해시로 묶인 구형 카탈로그는 계속 지원합니다.

### 정리 항목과 호환성

- 실행 코드·테스트·공개 API에서 쓰이지 않는 `download_generic`, `intervals_mask`, `load_recommendation`, `positive_report`, `describe_storage`와 `SPLITS`, `candidate_source_rows`를 제거했습니다. CPU 평가 재개 코드는 백업 파일의 해시를 검사하고 검사 함수의 반환값은 보관하지 않습니다. 현재 화면에서 생성하지 않는 `.listen-guidance`, `.listen-review-progress`, `.listen-skip-next`, `.source-meta`의 스타일 규칙을 제거했습니다. 관련 Python 검사 216개와 화면 계약 10개를 통과했습니다.
- 테스트에서만 실행되던 MIT RIR 어댑터를 걷어내고 실제 다운로드 대기열에서 기존 검사를 실행하도록 바꿨습니다. 변경 전후 자료 준비 검사 100개가 각각 통과했고, 공급자 목록과 표본 WAV 270개의 SHA-256이 같았습니다. `mit-adapter-after/wav-parity.json`에서 확인할 수 있습니다.
- 낡은 `build/lib`의 결과 HTML 11,981바이트가 직접 빌드한 wheel에 들어가는 것을 별도 사본에서 재현했습니다. 빌드 복사본, pytest 캐시, 소스 패키징 메타데이터와 쓰지 않는 검사 캐시 170개 파일(36,832,468바이트)을 SHA-256 대조 후 휴지통으로 보냈습니다. 복구본과 목록은 새 검사 폴더에 있습니다. 근거는 `stale-wheel-reproduction.json`, `retired-data-inventory.json`, `retired-data-proof.json`입니다.
- 수정 전후 동봉 모델의 추론 결과, 공개 자료 목록, 현재·이전 Studio 단계 계약, 세 완료 작업의 결과와 영수증을 읽기 전용으로 대조했습니다. `before-parity.json`과 `after-parity.json`의 SHA-256이 같습니다. 호환성은 미사용 코드만 정리한 정확한 소스 해시에 적용합니다.
- 설치 버튼과 64비트 Windows 실행 요건, CUDA 학습 장치, 캐시 위치, 평가·추천 재개 단위, 독립 Final의 전제 조건을 현행 동작에 맞췄습니다. 이전 끝 음절 검수 문서는 조사 당시의 근거와 현재 재시도 범위를 기록합니다.

### 검증 결과

- 같은 테스트 항목으로 수정 전후 전체 Python 검사를 실행했습니다. 각각 2,911개 통과, 7개 생략, 실패 0개였습니다. 생략 사유는 Windows 링크 권한 5개, 선택 음성 표본 1개, 별도 CUDA 확인용 검사 1개입니다. 화면 계약 10개도 전후 모두 통과했고, 활성 코드·설정·테스트에서 제거한 이름의 참조는 검색되지 않았습니다. `suite-comparison.json`, `before-pytest.xml`, `after-pytest.xml`에 결과가 있습니다.
- 수정 전후 wheel·sdist를 빌드했습니다. 변경 후 직접 빌드한 wheel까지 포함한 세 배포본에서 오래된 HTML이 빠졌고, 두 wheel의 라이브러리 파일 160개가 각각 소스와 같았습니다. 격리 설치에서도 소스와 동일한 자료 로딩 및 추론 결과를 확인했습니다. 수정한 배포용 사용 문서와 로컬 Markdown 링크 85개도 확인했습니다. 근거는 `after-package-proof.json`, `after-source-and-docs-proof.json`입니다.
- 기존 가상환경에서 발견한 별도의 오래된 HTML 사본은 라이브러리 파일과 실행기의 복구본을 만든 뒤 제거했습니다. 작업 중인 Studio 프로세스가 없음을 확인하고 검증한 wheel로 해당 라이브러리만 재설치했습니다. `koww sample`과 동일성 검증이 통과했고, 설치 파일 160개 및 다른 배포 패키지 99개의 메타데이터를 확인했습니다. 근거는 `venv-library-before.json`, `venv-library-after.json`입니다.

자료 경로와 출력 비교는 로컬 자료 및 보관한 세 완료 작업을 사용했습니다. 원격 제공자 응답과 새 GPU 학습은 이번 검증 범위 밖입니다.

## GPU 학습 흐름과 자원 사용 개선

### 전체 절차 재검증 작업

후보 비교에는 고정 자료의 소규모 표본을 사용합니다. 같은 입력·설정으로 기준 경로와 처리 구조가 다른 후보를 실행하고, 준비·계산·검사·저장 시간, 실제 자원 사용량, 완료·재개 근거를 기록합니다. 검증한 후보를 적용한 뒤 새 웹 작업에서 제한·고자원 조건을 모두 실행합니다. 모델 채택을 위한 새 성능 기준은 두지 않고 기존 기술 검사와 평가 조건을 사용합니다.

| 순서 | 범위 | 실행할 비교와 검증 |
| --- | --- | --- |
| 1 | 장치·자료 준비 | 이전 결과의 재사용 근거와 HDD에서 반복 읽는 작업을 찾고, 검증하면서 전달하는 방식과 분리 처리 방식을 비교합니다. |
| 2 | 기준 목소리·사전 검수·본생성·유사어 | 분류별 완전 묶음, 분류나 문구 간 작업 편성, 합성과 증거 저장의 병행, 그래프 재사용을 실제 표본으로 대조합니다. 후보·재시도·재개 기록을 대조합니다. |
| 3 | 증강·특징·학습·모델 묶음 | 전처리·GPU 계산·쓰기의 순서를 점검하고, 저장 순서 읽기·표본 순서 복원·GPU 적재에서 전체 비용과 계산 계약을 비교합니다. |
| 4 | 평가 준비·채점·결과 | 읽기와 무결성 검사, GPU 계산, 점수 저장과 집계를 점검하고 동일 프레임·이벤트·체크포인트를 만드는 대안을 비교합니다. |
| 5 | 웹 전체 검증 | 검증된 두 자원 조건의 새 웹 작업과 비교 기준을 같은 규모·자료·평가 조건으로 점검합니다. 각 작업자가 실제로 선택한 경로, 제한 요인과 전체 시간을 저장합니다. |

기준 목소리의 다음 비교에서는 전체 자동회귀 계산 구조를 다룹니다. 현재 Qwen의 동적 캐시 및 후보가 끝날 때까지 같은 폭으로 계산하는 실행을 기준으로, 코드 예측만 캡처하는 경로, 마스크가 있는 고정 KV 버퍼의 talker까지 캡처하는 경로, 종료 후보를 계산에서 제외하는 경로를 고정한 소규모 자료로 비교합니다. 모델 적재와 첫 그래프 준비 시간을 따로 측정하고 작업 전체 시간에도 합칩니다. [vLLM-Omni 음성 생성 처리 구조](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/qwen3_omni_tts_performance_optimization/)

- 독립 실행기에 원래의 VoiceDesign 가중치를 연결하는 후보를 마련했습니다. 현재 Windows의 PyTorch 2.8·Transformers 4.57과 요구사항이 일치하는 Faster Qwen3-TTS 0.2.6의 배포 파일 SHA-256과 격리 import를 확인했습니다. 이 엔진은 코드 예측기와 talker의 GPU 그래프를 각각 사용하며 자체 디코딩 루프에서 토큰을 생성합니다. RTX 4090을 볼 수 있는 Ubuntu WSL과 프로젝트 볼륨도 확인했습니다. vLLM-Omni의 Linux CUDA 패키지 설치와 그 엔진의 실측은 별도로 남습니다. [Faster Qwen3-TTS 0.2.6](https://pypi.org/project/faster-qwen3-tts/0.2.6/) · [vLLM-Omni Qwen3-TTS 실행 안내](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Qwen/Qwen3-TTS.md)
- 종료 후보 제거의 소규모 검증에서는 다섯 후보의 종료 시점이 다를 때 KV 캐시, 입력 마스크와 위치, 남아 있는 후보의 행 번호가 함께 이동하는지 먼저 확인했습니다. 설치된 Qwen·Transformers의 작은 CPU 모델에서 같은 토큰·종료와 복원한 행을 확인했습니다. 보관한 다섯 후보 두 분류의 종료 시점으로 보면 약 21~22%의 생성 행을 줄일 수 있습니다. 실제 GPU 시간에는 행을 압축하는 비용을 포함해 확인합니다. [Orca의 반복 단위 일괄 처리](https://www.usenix.org/conference/osdi22/presentation/yu)
- 기준 목소리의 코드 예측기만 CUDA 그래프로 실행한 대안은 실제 학습·평가용 두 분류에서 제한 조건의 전체 합성·검사 시간을 26.61→17.89초와 25.48→18.86초, 고자원 조건을 13.89→5.97초와 11.84→4.69초로 줄였습니다. 각 조건에서 원래와 같은 묶음과 시드를 사용했습니다. 전체 20개에서 디코딩한 원본·검수용 샘플, 발화 종료, 기술 검사, CPU·GPU 난수 상태가 같았습니다. 새 파일의 WAV 헤더에는 라이브러리가 기록한 생성 시각 차이가 있었습니다. 근거는 `storage/checks/20261201-095940-voicedesign-predictor/`의 `parity-both-v1.json` 및 두 `report.json`입니다.
- 종료 즉시 배치를 줄이는 경로를 실제 제한 조건의 한 분류에서 실행했습니다. 고정 5개와 같은 프롬프트·시드에서 GPU 처리 행이 300→234개, 합성과 기술 검사 시간이 14.82→13.09초였습니다. 같은 시험의 이전 4+1 기준은 23.65초였습니다. 새 경로의 음원 5개는 모두 기술 검사를 통과했고 배치에서 후보가 빠질 때 난수 소비 순서가 바뀌어 PCM도 달라졌습니다. 최대 작업 그룹 커밋은 13.72GiB, PyTorch 예약은 4.90GiB였습니다. `storage/checks/20261201-supply-lease/voice-design-compaction-1796087327771749600.json`에 기록했습니다.
- Windows에서 실행한 독립 디코더는 제한 조건에서 학습·평가용 분류 모두의 후보 10개를 완성했습니다. 첫 실행의 그래프 준비를 포함해 합성 호출은 합계 19.72초, 전체는 88.24초였습니다. 음원 한 개에서 긴 내부 무음으로 첫 시도가 제외되어 기존 검사에 따라 계획된 다음 시드로 합격했고, 별도로 기록한 나머지 시간에는 검수·WAV와 영수증 입출력이 포함됩니다. 첫 결과에서는 HDD 대기가 커서 다른 실행과 전체 시간을 직접 비교하지 않습니다. 같은 확인된 WAV를 다시 가공해서 게시하는 방식과 검증된 바이트를 바로 게시하는 방식을 분리해 대조합니다. 근거는 `storage/checks/20261201-100300-reference-engines/external-limited-v1/summary.json`입니다.

- 기준 목소리의 기준 소스와 관련 회귀 결과는 `storage/checks/20261201-092055-045-adaptive-reference/`에 기록합니다. 이전 10개 표본에서는 분류별 5개 합성이 가장 빨랐습니다. 새 프로젝트에서 저장하는 실행 정책에 새 경로를 연결하고, 장치·할당기·호스트 여유에 따른 선택과 재시도를 분류별로 기록하는 후보를 검증합니다. 기존 설정과 후보 계획의 계산·검수 근거는 읽기 전용으로 대조합니다.
- 공식 VoiceDesign 예제에서 동일 호출에 여러 지시문을 넣는 방법을 확인했습니다. vLLM-Omni의 생성·디코딩 병행과 ONNX Runtime의 장치 메모리 바인딩은 처리 구조 후보로 검토합니다. 실행 중인 Windows·Qwen 계약에서 실측한 결과에 따라 채택합니다. [Qwen VoiceDesign 예제](https://github.com/QwenLM/Qwen3-TTS/blob/main/examples/test_model_12hz_voice_design.py) · [vLLM-Omni TTS 처리 최적화](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/qwen3_omni_tts_performance_optimization/) · [ONNX Runtime I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)
- vLLM-Omni의 현재 GPU 설치 요건은 Linux입니다. 이번 Windows 경로에서는 기존 Qwen 가중치와 실행 환경으로 검증할 수 있는 합성 방식부터 실측합니다. [vLLM-Omni GPU 설치 요건](https://docs.vllm.ai/projects/vllm-omni/en/stable/getting_started/installation/gpu/)
- 앞 단계의 적응형 묶음 실험에서는 최소 여유가 1GiB 이상이면 분류의 후보 5개를 함께 합성하고, 여유가 줄면 4개 묶음과 단건 CUDA 경로를 사용했습니다. 선택과 제한 요인은 `dispatch.json`에 저장했으며 기존에 만든 프로젝트의 후보 계획과 시드를 보존합니다.
- 새 Studio 작업은 기준 목소리에서 코드 예측기 CUDA 그래프와 메모리를 적게 쓰는 정적 디코더를 구분합니다. 모델 적재 뒤 VRAM·PyTorch·물리 RAM·커밋 여유를 확인하고, 지원 여부와 여유에 따라 실행합니다. 선택한 경로와 실제 실행 및 실패 근거는 후보 계획에 바인딩합니다. 이전 4+1 경로는 그 정책으로 저장한 작업에 적용합니다.
- 새 코드의 실제 후보 생성 진입점에 같은 학습용·평가용 계획을 입력했습니다. 제한 16GiB Job·4.75GiB PyTorch에서 정적 디코더가 두 분류를 선택했고, 고자원 26GiB Job·20GiB PyTorch에서 코드 예측기 CUDA 그래프가 두 분류를 선택했습니다. 각 환경에서 후보 10개가 기존 기술 검사를 통과했습니다. 제한 조건은 첫 분류의 후보 한 개를 계획된 다음 시도로 재생성했습니다. 두 조건에서 후보와 계획·경로·종료 기록의 해시를 확인했고 모델을 싣지 않고 재개했습니다. 작업 그룹 피크는 약 13.74GiB, PyTorch 최대 예약은 각각 4.24·4.79GiB였습니다. 근거는 `storage/checks/20261201-supply-lease/`의 `20261201-103016-656-engine-live-low/engine-integration.json`과 `20261201-103125-395-engine-live-high/engine-integration.json`입니다.
- 실제 진입점에서 같은 저장 계획의 후보 5개를 각 자원 조건으로 생성했습니다. 고자원 26GiB Job·20GiB PyTorch에서 시스템 커밋이 제한 요인이었지만 여유가 있어 5개 묶음을 선택했습니다. 메모리 압박 시험의 16GiB Job·4.75GiB PyTorch에서는 할당 여유 752MiB에서 4+1을 선택했습니다. 두 조건 모두 모든 후보가 첫 시도에서 기술 검사를 통과했고, 저장한 계획으로 다시 열 때 모델을 싣지 않고 같은 후보를 확인했습니다. 기존 실제 후보 5개와 저장된 검수 파일은 읽기 검증을 통과했습니다. 근거는 `storage/checks/20261201-092055-045-adaptive-reference/`의 `live-high/audit.json`, `live-pressure/audit.json`, `studio-reference-compatibility-proof.json`, `contract-parity.json`입니다.
- 실제 사전 검수·유사어 표본 16개에서 기존 CUDA 혼합 음성 경로는 제한·고자원 양쪽에서 보관한 WAV 해시를 모두 재현했습니다. GPU 합성과 CPU 검증·저장 병행도 PCM과 종료 결과가 같았지만 순수 검증·저장은 약 0.1초였고 유사어에서는 두 조건 모두 더 오래 걸렸습니다. 코덱 일괄 인코딩은 생성 토큰·PCM이 달랐고, 문구를 섞는 대안은 두 조건에서 더 오래 걸렸습니다. Talker까지 캡처하면 서로 다른 길이의 참조가 사용하는 패딩 마스크를 처리하지 못했습니다. 추가 비교에서는 코드 예측기만 캡처해 고정 표본 16개의 합성 시간을 58~64% 줄였으며 PCM·기술 검사·종료·난수 상태가 일치했습니다. 운영 경로는 같은 조건을 실제 입력에서 확인해 선택합니다. 근거는 `storage/checks/20261201-092800-clone-stage-routes/`의 `comparison-v1.json`과 `comparison-predictor-v1.json`입니다.
- 운영 혼합 음성 진입점을 제한·고자원에서 각각 실행했습니다. 기준 목소리 길이가 다른 사전 검수와 유사어 표본에 코드 예측 그래프를 선택했고, 16개 전부 기존 오디오의 WAV·PCM·종료·기술 검사와 일치했습니다. 각 단계의 두 번째 호출은 약 5.6~7.2초에서 2.1~2.5초로 줄었습니다. 두 번의 호출만 측정한 유사어 전체 시간은 제한 27.61→53.58초, 고자원 14.40→18.54초였습니다. 그래프 확인에 필요한 합성과 파일·진행 기록 처리 시간이 포함됩니다. 정책에는 보관 실행의 6회 예정 작업을 적용했고, 6회 전체의 처리 시간은 비교하지 않았습니다. 근거는 같은 폴더의 `comparison-frozen-production-v1.json`입니다.
- 일반 비호출 특징 가져오기는 연속 배치의 파일 해시와 행 검사를 같은 읽기로 처리하도록 바꿨습니다. 실제 특징 8,192행을 같은 조건에서 검사할 때 중앙값은 새 해시 검증 87.02→49.83ms, 확인한 해시 재사용 68.29→39.01ms였습니다. 12개 메타데이터 영수증의 바이트가 일치했습니다. 같은 실제 조각을 특징 추출과 학습에서 한 번만 전체 검증하도록 Windows 읽기 전용 핸들로 연결하는 후보도 비교했습니다. 동일 샘플과 변경 거부를 확인했고 생산 작업자의 수명 관리와 CUDA 적재는 별도로 검증합니다. 근거는 `storage/checks/20261201-093440-939-generic-import/runtime-1796085569148678500/summary.json`과 `storage/checks/20261201-supply-lease/confirmed/summary.json`입니다.
- 자료 가져오기의 실제 작업 트리 검사는 183개가 통과했습니다. 제한된 고정 RAM 버퍼와 별도 CUDA 전송 스트림을 조합하는 학습 후보에서는 8회 갱신의 입력 바이트·표본 노출 순서·난수 체크포인트가 일치했습니다. 이 비교는 CPU에서 전송 입력을 준비한 결과이며, CUDA 갱신 처리 시간과 자원 사용은 검증 대상으로 남깁니다. 근거는 `storage/checks/20261201-094455-561-generic-verified/pytest.xml`과 `storage/checks/20261201-supply-lease/training-transfer-1796086322386417200.json`입니다.
- 채점 입력의 SHA-256 확인과 디코딩을 같은 불변 바이트로 처리하면 같은 짧은 WAV 64개에서 점수·클립·평가 지표가 같았고, 제한 조건의 1.526→1.239초, 고자원 조건의 1.438→1.285초에 끝났습니다. 1MiB RAM에서 긴 음원을 파일에 내리는 경로는 혼합 표본이 57.35→91.34초로 늘었습니다. CUDA 전처리·임베딩·세 판별기를 장치에서 이어 계산하는 후보는 길이가 다른 65개에서 32개 채점 뒤 재개해 프레임 점수 43,076개와 클립·지표 해시를 모두 재현했습니다. 짧은 작업과 재개에 걸린 시간에는 일관된 개선이 없었습니다.
- 한 장시간 녹음의 시간축을 128프레임 단위로 묶는 채점 후보를 동일한 WAV 129개에서 비교했습니다. 제한 조건 57.35→2.63초, 고자원 조건 56.64→1.74초였습니다. 집계 지표는 동일했고 장시간 녹음에서 프레임 점수 56,196개 중 437개가 바뀌었습니다. 최대 절대 차이는 약 0.0000108입니다. 기존 채점과 같은 점수를 요구하는 실행에는 연결하지 않았습니다. 근거는 `storage/checks/20261201-092749-919-evaluation-structural/`의 개별 실행과 `gpu-{high,limited}-temporal-mixed-comparison.json`입니다.
- 장시간 음원에서 멜 변환과 판별기를 원래 입력 크기로 실행하고, 해당 멜의 임베딩만 시간축으로 묶는 경로를 검증했습니다. 제한 조건의 129개 음원에서 채점 57.35→21.45초, 고자원 조건의 별도 594.72초 음원에서 24.80→15.87초였습니다. 프레임 점수, 클립 및 집계 해시가 모두 일치했습니다. 검증된 Windows RTX 4090 런타임과 실행 전 여유 자원을 확인하며 실제 음원의 첫 묶음에서 임베딩 값을 대조합니다. 해당 경로의 작업 그룹 피크는 2.63·2.59GiB였습니다. 같은 실행의 웹 전체 시간은 별도로 검증합니다. 근거는 위 검사 폴더의 `gpu-limited-production-embedding-first-comparison.json`과 `gpu-high-production-embedding-second-comparison.json`입니다.
- 여러 음원을 함께 평가하다 길이가 긴 음원 하나가 남으면 이전 계산의 멜·특징 이력을 이어 받아 같은 묶음 임베딩을 적용합니다. 서로 다른 긴 원본을 사용한 제한·고자원 혼합 표본에서 각각 49.11→22.63초, 26.84→16.19초였고, 전환 직전·직후와 이후 경계를 포함해 점수·클립·집계 해시가 일치했습니다. 새 재개 기록은 채점 경로와 해시도 확인합니다. 관련 회귀 검사는 124개 통과, 선택 CUDA 검사 1개 생략입니다. 위 폴더의 `gpu-limited-mixed-tail-first-comparison.json`과 `gpu-high-mixed-tail-second-comparison.json` 및 `storage/checks/20261201-102650-762-evaluation-mixed-tail-regression/pytest.xml`에 기록했습니다.
- 특징 추출 전처리는 호출어 원본의 동일한 발화 구간을 증강 회차마다 열고 디코딩합니다. 실제 호출어 78개와 보관한 소음·잔향 설정을 고정해 16개 구간만 메모리에 재사용한 후보를 비교했습니다. 두 전처리 작업자에서 R3 중앙값은 4코어 0.450→0.386초, 16코어 0.448→0.393초였고 R5는 각각 0.746→0.618초, 0.750→0.630초였습니다. 증강 PCM·저널이 모두 일치했습니다. R1은 각 원본을 한 번만 사용하므로 재사용 이득이 없었습니다. 실제 진입점에서는 읽는 파일의 동일성과 여유 RAM을 확인하는 비용까지 포함해 재비교합니다. 근거는 `storage/checks/20261201-092055-045-adaptive-reference/round-audio-{4,16}-core.json`입니다.
- 실제 네 특징 풀의 같은 배치를 학습할 때 순전파·역전파와 AdamW 전체를 캡처하면 난수와 샘플 순서는 같았지만 가중치가 달랐습니다. 순전파·손실·역전파만 캡처하면 같은 가중치와 평가 입력을 얻었습니다. 실제 학습 함수의 제한·고자원 조건에서 240회 갱신, 120회 일시정지 뒤 재개, ONNX 해시와 학습 기록 일치를 확인했습니다. 예열 후 20회 갱신 중앙값은 제한 70.80→37.63ms, 고자원 80.74→37.62ms였습니다. 그래프 검증·준비는 약 76~84ms였으며 운영 경로는 잔여 갱신, 자원 여유와 수치 일치를 확인합니다. 근거는 `storage/checks/20261201-101000-training-graph/production-{limited,high}-v4/`입니다.
- FSD50K 분할 ZIP에서 원본을 풀지 않고 바로 정규화한 후보는 실제 6개 음원에서 기존 원본·WAV·PCM 해시와 영수증을 재현하고 원본 파일 3.42MB의 쓰기를 줄였습니다. 같은 방식으로 게시하도록 맞춘 두 실측의 소요 시간이 서로 엇갈려 보관된 자료 경로를 운영 단계에서 유지합니다. 근거는 `storage/checks/20261201-supply-lease/common-direct-zip-1796088034516091300/summary.json`입니다.

### 새 실행 정책의 Chrome 완료 검증

같은 RTX 4090에서 비교 기준과 새 정책의 제한·고자원 실행을 각각 새 Chrome 프로젝트로 검증했습니다. 같은 호출어·유사어·기준 후보 지시 및 시드·자료 발췌본을 사용했습니다. 학습용과 평가용에서 첫 두 후보를 검증용으로 선택했고, 후보 생성 방식에 따라 이후 WAV와 모델에 차이가 날 수 있습니다. 세 실행 모두 단계 기록 24개, CUDA 학습 모델 3개와 ONNX 3개, CUDA 평가 70개 및 모델 비교 화면을 확인했습니다. 작업 시간은 단계 작업자의 시작부터 완료까지와 기준 목소리 후보 작업을 합산했습니다. 검수 대기와 작업 사이의 브라우저 대기는 집계 밖입니다.

| 작업자 실행 구간 | 이전 고자원 | 새 제한 조건 | 새 고자원 |
| --- | ---: | ---: | ---: |
| 합계 | 231.08초 | 211.39초 | 191.83초 |
| 기준 목소리 후보 두 분류 | 58.41초 | 36.81초 | 18.91초 |
| 호출어 사전 샘플 | 25.69초 | 26.98초 | 25.89초 |
| 호출어 본생성 | 46.04초 | 40.44초 | 41.64초 |
| 유사어 생성 | 36.17초 | 41.56초 | 41.92초 |
| 특징 추출 | 4.03초 | 3.80초 | 3.82초 |
| 학습 | 3.13초 | 3.22초 | 3.16초 |
| 성능 평가 | 33.33초 | 34.77초 | 33.27초 |
| 최대 작업 그룹 커밋 | 13.90GiB | 13.90GiB | 13.90GiB |
| 최대 PyTorch 예약 | 4.88GiB | 4.66GiB | 4.93GiB |

- 제한 조건 두 분류는 `lower_memory_decoder`를 기록하고 정적 KV 디코더를 실행했습니다. 고자원 두 분류는 `cuda_replay_headroom`을 기록하고 코드 예측기 CUDA 그래프를 실행했습니다. 학습은 네 소형 특징 풀을 GPU에 두고 3회 갱신 작업에서 `short_workload`로 즉시 실행을 선택했습니다. 평가는 짧은 음원들이 함께 남아 `multiple_sessions`에 해당하는 기존 프레임 단위 CUDA 경로를 실행했습니다. 그래프 학습과 긴 음원에서의 묶음 임베딩은 위의 별도 CUDA 비교에서 검증했습니다.
- 시험 상한은 제한 조건 Windows 작업 그룹 16GiB·PyTorch 8GiB, 고자원 26GiB·20GiB입니다. 제한 조건의 기준 목소리 작업에는 PyTorch 4.75GiB를 적용했습니다. 상한은 검증 작업 래퍼에서 강제했습니다. 운영 단계는 실제 장치의 여유를 확인해 실행 방식을 선택합니다. 보드 전체 사용량에는 화면 표시와 기타 할당이 더해지며 새 두 실행에서 8.13·8.07GiB를 관측했습니다.
- 고자원 작업 시간 합계는 39.25초(17.0%) 줄었고, 기준 목소리 후보 생성이 가장 크게 단축됐습니다. 유사어 생성은 이 표본에서 5.75초 늘었습니다. 공개 자료의 새 다운로드와 전체 분량의 입고·연결에는 고정 발췌 자료 어댑터를 사용했습니다. 이번 소스의 운영 규모 전체 실행과 다른 물리 GPU의 결과는 남아 있습니다. 세 실행의 작업 파일·기준 목소리 선택·자원 기록은 `storage/checks/20261201-094500-small-web-e2e/workflow-audit-20261201-110702.json`과 각 실행 폴더의 `chrome-result-proof.json`에서 확인합니다.
- 별도 읽기 검증에서 세 실행의 평가 입력 WAV 70개씩, 모델, 점수, 클립, 화면 연계 영수증의 해시와 순서가 일치했습니다. 실행 사이에 생성된 WAV와 학습 가중치는 달라져 전체 점수가 서로 달랐습니다. 모델 품질의 전후 비교에는 이 기록을 사용하지 않습니다. 근거는 `storage/checks/20261201-094500-small-web-e2e/workflow-evaluation-bindings-20261201-110702.json`입니다.
- 완료 실행을 점검하면서 호출어·유사어 런타임의 후속 단계가 공유 실행 파일을 덮어쓰는 것을 확인했습니다. Studio는 각 작업의 `tts-execution.json`에 런타임별 선택 근거를 저장하고 작업 결과에 해시를 연결합니다. 이전 Chrome 실행에는 이 기록을 소급하여 추가하지 않습니다. 평가 재시도가 손상된 첫 체크포인트만 계속 선택하는 경우도 재현했습니다. 이제 입력 계약이 맞는 유효한 기록의 기존 순서를 보존하고, 손상된 시도는 보관한 채 다음 기록이나 새 폴더를 사용합니다. 합성 기록 회귀와 평가 재개 관련 76개가 통과했습니다. 세 기준 목소리 정책의 계산 계약과 채점 서명은 위 두 수정 전후에 일치했고, 현재 코드로 보관된 세 Chrome 실행의 결과를 읽기 검증했습니다. 근거는 `storage/checks/20261201-112042-254-tts-stage-report-live/pytest.xml`, `storage/checks/20261201-111917-178-evaluation-partial-recovery-final/pytest.xml`, `storage/checks/20261201-113200-final-verify/current-compatibility.json`입니다.
- 감지 설정 비교 2,376건을 저장하는 방식도 비교했습니다. 실제 Chrome 점수에서 비교마다 동기화한 실행 26.46초, 32건 묶음 1.28초, 128건 묶음 1.02초였습니다. 결과가 달라지는 조합만 계산하는 대안은 잠재적으로 줄일 수 있는 계산이 0.4초뿐인 표본이어서 저장 비용을 먼저 줄였습니다. 32건을 적용해 128건과의 시간 차이 0.27초를 감수하고 비정상 종료 때 재계산할 최대 범위를 줄였습니다. 명시적 일시정지, 진행 콜백 중단 및 마지막 행의 부분 쓰기에서 재개를 확인했습니다.
- 같은 저장 점수를 실제 Studio 평가 단계로 실행해 감지 설정 비교 구간 27.85→1.34초와 진행 상태 파일 쓰기 2,376→76회를 확인했습니다. 비교 기록, 검색 설정, 최종 추천, 영수증의 해시가 모두 일치했고 기존 점수·모델·작업 파일을 보존했습니다. 이 시간은 저장된 채점을 재사용해 감지 설정을 비교할 때의 측정값입니다. 세 정책의 계산 계약과 21개 단계가 일치하며 관련 회귀 검사 136개가 통과했습니다. 근거는 `storage/checks/20261201-113624-672-recommendation-durability/summary.json`과 `storage/checks/20261201-114900-final-journal/`의 `studio-recommendation-comparison.json`, `calculation-contract-parity.json`, `targeted.xml`입니다.

최종 소스로 Python 검사 2,911개가 통과하고 7개가 생략됐습니다. 생략 이유는 Windows 링크 권한 5개, 선택 음성 fixture 1개, 별도 실행하는 CUDA 검사 1개입니다. 웹 화면 계약 10개가 통과했습니다. wheel과 sdist를 빌드했고, wheel 파일 160개를 소스와 대조했습니다. 동봉 WAV 53프레임의 감지 1건과 전체 추론 결과가 소스 CLI·wheel CLI·Python API에서 같았습니다. 결과를 기록하기 전 배포 소스와 실제 작업 트리의 399개 파일을 대조했습니다. 근거는 `storage/checks/20261201-114900-final-journal/`의 `pytest.xml`, `browser/summary.json`, `installed-wheel-proof.json`, `workspace-release-proof.json`입니다.

이번 소스에서 추가 확인이 필요한 순서는 다음과 같습니다.

1. `tts_runtime.py`의 CUDA 합성 자격 검사는 묶음을 다시 실행할 때 빠른 결과를 냈지만, 두 묶음만 실행한 유사어 작업은 검증과 저장을 포함해 길어졌습니다. 같은 참조와 문구로 예정된 6회 전체를 번갈아 실행하고, 준비·합성·파일 저장을 분리해 실제 손익분기점을 확인합니다.
2. `reference_attempt.py`와 `gpu_evaluation.py`의 자동 선택은 같은 RTX 4090의 두 제한에서 확인했습니다. 물리 VRAM이 작은 장치에서 모델 적재 피크와 대체 경로의 종료를 같은 절차로 확인합니다.
3. `studio_data.py`의 공개 자료 준비와 연결은 이번 웹 실험에서 소규모 발췌 자료를 사용했습니다. 전체 다운로드부터 평가까지의 최신 소스 시간은 운영 규모를 따로 실행해 확인할 수 있습니다.

### 기준 목소리 생성 추가 비교

작업 착수 시 소스에 있던 기준 목소리 네 개 묶음은 두 웹 자원 조건에서 완료를 확인했습니다. 보관된 단건 실행과는 입력 시드와 파일 캐시 상태가 달라 네 개 묶음의 채택 근거로는 부족했습니다. 추가 비교에서는 실제 저장 계획의 두 분류에서 후보 10개의 지시문과 생성 설정을 고정했습니다.

| 후보 10개에 적용한 방식 | 제한 조건 | 고자원 조건 |
| --- | ---: | ---: |
| 한 개씩 생성 | 190.53초 | 187.77초 |
| 당시 기준, 분류마다 4+1 | 85.33초 | 88.16초 |
| 분류마다 다섯 후보를 한 번에 생성 | 54.37초 | 55.10초 |
| 두 분류를 합쳐 4+4+2 묶음 | 71.02초 | 71.41초 |
| 분류별 4+1 합성과 이전 묶음 검증·저장 병행 | 85.62초 | 82.42초 |

같은 RTX 4090에서 Windows Job·PyTorch 상한을 16·8GiB와 26·20GiB로 적용하고 두 조건의 실행 순서를 뒤집었습니다. 표의 시간에는 합성·기술 검사·WAV 저장이 포함되며 모델 적재와 예열은 별도로 기록했습니다. 모든 방식의 후보 10개가 첫 시도에서 통과했고 재생성한 WAV 100개의 파일 해시를 확인했습니다. 5개를 한 번에 생성하면 두 조건에서 4+1보다 시간이 각각 36.3%, 37.5% 줄었고 PyTorch 최대 예약은 4.90GiB에서 5.08GiB로 늘었습니다. 4+1의 검증·저장 병행은 PCM이 일치했고 시간 이득은 두 조건에서 일관되지 않았습니다. 묶음 구성이 달라진 5개 경로는 난수 소비가 달라 PCM도 달라졌습니다.

다섯 개 묶음은 두 분류 표본에서 가장 빨랐습니다. 이 비교의 운영 기준 경로는 분류별 4+1이었습니다. 별도 GPU 작업에서 적용한 자원 기반 경로와 재개 검증은 위에 정리했습니다. 근거는 `reference-route-trials-20261201-083251/comparison.json` 및 각 조건의 `summary.json`입니다.

| 순서 | 범위 | 확인할 내용 | 상태 |
| --- | --- | --- | --- |
| 1 | 기존 절차 기준선 | 작업 이력으로 병목을 확인하고, 수정 전 코드와 같은 입력으로 GPU 생성·특징 추출·학습·평가의 시간과 자원 사용량을 기록 | 보관 실행의 완료 단계 20개와 시간 이력, 동일 입력의 단계별 대조 자료를 확보했습니다. |
| 2 | 알고리즘 비교 | 생성 그래프와 배치, 특징 추출 묶음, 학습 자료 적재와 읽기, 평가 배치에서 시간과 최대 자원 사용량 비교 | 호출어 본생성·특징 추출·학습·채점에 이어 기준 목소리, 사전 검수용 샘플, 유사어의 소규모 대안을 위에 기록했습니다. |
| 3 | GPU 경로 자동 선택 | 가용 자원에 맞는 처리 경로를 고르고, 선택과 재개 근거를 저장 | 합성은 메모리 여유에 따라 CUDA 그래프와 일반 CUDA 묶음을 선택합니다. 학습은 CUDA 할당 여유와 호스트 커밋 한도를 확인해 GPU 캐시와 정렬한 mmap 읽기를 조합합니다. |
| 4 | 실제 웹 흐름 검증 | 제한 자원과 고자원 환경에서 호출어 입력부터 실제 생성·학습·평가 완료까지 검증하고 시간과 자원 사용량을 전후 대조 | 두 환경에서 실제 Chrome으로 호출어 입력부터 각각 48,137건 평가와 학습 결과 화면까지 확인했습니다. 단계 시간과 자원 관측값은 아래에 기록했습니다. |

Studio의 핵심 연산은 NVIDIA GPU로 고정합니다. 모델 채택 기준은 이 작업의 대상에서 제외합니다. 평가 실행의 호환성과 기존 자료에 묶인 기록은 각 단계의 검사와 저장 근거로 확인합니다.

### 단계별 처리 구조 검증 범위

웹에서 시작한 작업이 호출어 입력부터 평가 결과까지 도달하는 경로를 기준으로 봅니다. GPU 여유와 작업 그룹의 커밋 한도는 장치별 실행 방법을 고르는 입력입니다. 단일 작업을 완료하는 데 드는 준비·전송·계산·저장 시간과 자원 최대치를 각각 기록하고, 단계 결과와 재개에 필요한 영수증·체크포인트를 검증합니다.

| 범위 | 비교할 처리 구조 | 현재 근거와 남은 확인 |
| --- | --- | --- |
| 초기화·자료 준비 | 출처 검증을 마친 사본의 재사용과 다시 받기, 공통 평가 음원의 기존 파생물 재사용과 재정규화 | 검증된 자료 이동과 재개를 수정했습니다. 실제 구간 8개에서 정규화 WAV 재사용의 호환성을 확인했습니다. 전체 공통 평가 자료의 재사용 시간은 남아 있습니다. |
| 기준 목소리·호출어·유사어 생성 | 순차 CUDA 연산, GPU 합성 묶음, 그래프 캡처 후 재실행을 모델 적재·프롬프트·실패 재시도까지 포함해 비교 | 호출어 복제에서 그래프와 일반 CUDA 묶음의 동일성과 메모리 전환을 실측했습니다. 두 환경에서 각각 호출어 3,000개와 유사어 160개를 저장했습니다. |
| 특징 추출 | 순차 대비 파일 읽기·전처리와 GPU 추론의 중첩, 순서와 저장 시점을 보존한다면 전송과 특징 쓰기의 중첩도 비교 | 실제 음원 1,000개에서 전처리 선행 방식이 두 환경 모두 순차 방식보다 빨랐고 산출물이 동일했습니다. 추가 쓰기 중첩에서는 일관된 이득이 확인되지 않았습니다. |
| 학습 | 무작위 디스크 접근, 디스크 순서 읽기, 검증한 자료의 GPU 부분·전체 캐시를 비교 | 실제 특징으로 40회와 10,000회 갱신을 대조했습니다. 보조 자료 우선 캐시의 입력 바이트가 동일했고 두 웹 실행에서 각각 CUDA 학습 3개와 ONNX 내보내기를 완료했습니다. |
| 평가·내보내기 | 점수 이력 저장 구조, 읽기·채점·체크포인트 쓰기의 순차 처리와 중첩, 결과 정리 비용을 비교 | 평가 이력 배열 변경, 다음 PCM 묶음 선행 읽기, 분류기 단일 세션 후보는 점수가 같았으며 속도 이득은 재현되지 않았습니다. 기존 채점 경로로 두 웹 실행에서 각각 48,137개를 채점하고 결과 화면까지 확인했습니다. |

- 이 작업의 로그와 산출물은 `storage/checks/20261130-162710-828-adaptive-pipeline/`에 둡니다. 시작 시 F 드라이브 여유는 1,192,572,059,648B, 장치는 Ryzen 7 5800X3D 8코어·16스레드와 RTX 4090 24GiB, RAM은 약 32GiB였습니다. 별도 보관된 동일 리비전의 Qwen 가중치를 읽고, 새 모델·임시 파일은 위 검사 폴더에 씁니다. 대용량 배경 자료 다운로드에 앞서 공유 자료의 참조와 해시를 확인합니다.
- 보관된 실제 Studio 실행에서 동작 확인용 모델의 호출어 본생성은 약 43분, 평가 단계는 약 58분이었습니다. 시험 모델용의 특징 추출은 약 306분, 학습은 약 160분이었습니다. 이는 이전 작업 기록에 따른 실행 합계로, 재시도·중단 조건과 당시 버전이 다릅니다. 동일 입력 전후 비교에는 이번 검사의 별도 기록을 사용합니다.
- 수정 전 CPU 통합 검사는 실제 특징 추출·학습·평가·내보내기 6단계를 33.6초에 완료했습니다. 합성 톤과 1회 학습 갱신을 사용하는 판정 절차 검사입니다. GPU 경로의 비교 기준은 이후 GPU 실측으로 기록합니다.
- 공식 자료에서 PyTorch 할당기 제한, ONNX Runtime의 CUDA 메모리 아레나와 CPU 스레드 수, Windows 프로세스 그룹의 커밋 한도를 확인했습니다. 전체 GPU 사용량과 각 라이브러리 내부 할당기 수치는 구분해 기록합니다. [PyTorch 2.8 메모리 관리](https://docs.pytorch.org/docs/2.8/notes/cuda.html#memory-management) · [ONNX Runtime CUDA 아레나](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#gpu_mem_limit) · [Windows Job 커밋 한도](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information) · [Qwen TTS 0.1.1](https://pypi.org/project/qwen-tts/0.1.1/)
- 실제 Qwen GPU 표본에서 기준 목소리 1개 생성은 모델 적재를 포함해 134.0초, 복제 모델 적재와 프롬프트 준비는 231.5초, 준비된 모델의 호출어 1개 생성은 2.4초였습니다. 관측 최대 커밋은 약 12.44GiB, PyTorch 최대 예약은 약 4.10GiB였습니다. 디스크 캐시 상태와 출력 조건을 고정한 반복 측정이 필요합니다. 근거는 `baseline-tts-cuda/measurements.jsonl`입니다.
- 17.28GB Generic 특징 파일에서 실제 768행씩 읽어 GPU로 전송한 8묶음의 합계는 기존 89.0초, 저장 순서로 읽은 경로 58.3초였습니다. 캐시 편향을 줄이기 위해 서로 겹치지 않는 입력 그룹을 번갈아 배정했고, 같은 인덱스에서 중복 행·원래 순서·실수 변환의 동일성을 따로 대조했습니다. 고정 입력의 실제 CUDA 학습 3회 갱신에서 ONNX·가중치·optimizer·sampler·난수 상태가 모두 같았습니다. 근거는 `feature-read-pairs.jsonl`, `gpu-training-candidate.log`입니다.
- 학습 자료 캐시는 장치 여유와 PyTorch의 프로세스별 할당 여유에서 학습용 2GiB를 남긴 뒤, 명시한 캐시 상한까지 고려합니다. 학습 기록의 `input_cache_plan`에는 제한 요인과 선택 용량, `delivery`에는 자료별 선택이 남습니다. 8GiB와 20GiB는 같은 장치의 PyTorch 할당기에만 적용한 비교용 상한이며, 두 실험은 동일한 기존 자료로 CUDA 갱신 40회를 실행합니다. 근거는 `gpu-train-allocator-8gib.log`, `gpu-train-allocator-20gib.log`입니다.
- 동일한 기존 특징과 난수 시드로 학습 40회와 ONNX 내보내기까지 실행했습니다. 8GiB의 전체는 455.7초, 학습 구간은 449.9초였습니다. 20GiB의 전체는 505.6초, 학습 구간은 3.1초였습니다. 20GiB에서 캐시를 채우는 데 500.0초가 걸렸습니다. 두 경로의 1·40번째 체크포인트와 ONNX는 일치했습니다. 프로세스 커밋 최대는 약 3.18·19.29GiB, PyTorch 예약 최대는 약 0.20·16.28GiB였습니다. 이 시험은 8→20GiB 단일 순서로 실행했으며 전체 Studio의 시간 비교로 사용하지 않습니다. 근거는 `gpu-train-allocator-comparison.json`입니다.
- Windows에서 GPU 캐시를 채울 때 관측한 커밋을 고려해, 운영체제가 보고한 커밋 여유도 캐시 선택에 반영합니다. 별도 1GiB Windows Job을 만든 표본에서는 이 조회값이 Job의 한도로 내려가지 않았습니다. 이 값과 강제 커밋 상한은 구분해 검증합니다. 근거는 `windows-job-commit-1gib.json`입니다. [Windows 메모리 상태 조회](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-memorystatusex) · [WDDM 메모리 세그먼트](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpu-segments)
- 캐시 적재 단계에서 동일 크기 302MB 구간을 네 개씩 읽어 GPU로 전송했습니다. 직전 전체 파일을 읽은 상태에서 기존 mmap 복사는 합계 0.732초, 파일 스트림 읽기는 0.243초였습니다. 표본에서 원본 FP16 바이트가 일치했습니다. 실제 HDD의 콜드 읽기, 전체 해시 검증을 포함한 적재 시간과 중단·재개는 별도 대조가 필요합니다. 근거는 `cache-priming-pairs.jsonl`입니다.
- 제한 경로에서 배치 6개의 행을 함께 정렬하는 방식도 비교했습니다. 같은 크기의 두 구간 합계는 배치별 정렬 39.16초, 묶음 정렬 29.53초였고, 중복 행과 원래 순서를 포함한 FP32 입력이 일치했습니다. HDD의 자료 무결성 검사와 동시에 측정한 표본입니다. 실제 적용 전에는 읽기 중 일시정지 지연과 재개 시 난수 상태를 확인합니다. 근거는 `training-read-windows.jsonl`입니다.
- GPU 캐시에 적재할 때는 각 CPU 블록을 최종 텐서로 직접 복사합니다. 이미 읽은 실제 FP16 자료를 같은 구간에 옮기는 비교에서 총 전송 시간은 0.234초에서 0.216초로, 임시 GPU 예약은 12MiB 줄었습니다. 저장된 바이트, CUDA 학습 3회 갱신의 결과, 단계별 계산 계약이 일치했습니다. 관련 경계 검사 10개가 통과했습니다. 근거는 `cuda-cache-transfer-comparison.json`, `gpu-cache-direct-parity.log`, `cuda-direct-final-contract.log`, `cuda-direct-validation.xml`입니다.
- 동일한 기존 평가 WAV 387개를 CUDA로 채점한 예비 관측은 배치 128에서 79.7초, 32에서 62.5초, 64에서 59.9초였습니다. 배치마다 점수 바이트 해시가 달랐으며 실험 순서와 캐시 상태의 영향이 남아 있습니다. 기존 평가 계산 계약은 유지합니다. 근거는 `eval-batch-128.json`, `eval-batch-32.json`, `eval-batch-64.json`입니다.
- 실제 Chrome에서 호출어를 입력해 도구·규모·자료 화면을 거쳐 새 프로젝트를 만들었습니다. 장치 선택 입력이 0개이고 저장된 실행 장치가 `cu128`임을 확인했습니다. 이 격리 프로젝트의 GPU 도구 준비 작업을 실제 실행해 9.7초 만에 마쳤습니다. 근거는 `gpu-wizard-browser.json`, `gpu-frontend-worker-verified.json`입니다.
- 기존 학습용 호출어 음원 48개의 SHA-256을 확인하고 실제 CUDA로 특징을 추출했습니다. 같은 음원을 역순으로 처리한 뒤 순서를 복원했을 때 결과 바이트가 일치했습니다. 근거는 `gpu-real-feature-sample.json`입니다.
- 실제 Studio 작업 프로세스 6개에서 작은 검증 자료의 특징 추출·학습·모델 묶음·평가 자료 준비·평가·결과 내보내기를 완료했습니다. 특징 추출과 학습은 CUDA에서 실행했고, CUDA 평가 음원은 17개였습니다. 생성한 결과 페이지를 Chrome에서 열어 1024px의 접속 안내, 1025·1280·1440px의 결과 표와 음원 탭을 확인했습니다. 격리 표본은 기존 합성 톤을 사용하며 모델 성능 확인이나 웹 전체 재실행에 포함하지 않습니다. 근거는 `isolated-cuda-stages/stages.jsonl`, `isolated-cuda-result-browser.json`입니다.
- 관련 Python 검사 277개와 Node 화면 계약 10개가 통과했습니다. 정렬 읽기의 동일성을 검증한 소스에 대해서만 기존 학습 계약을 인정하며, 수정 전후의 단계별 계산 계약 해시도 일치했습니다. 근거는 `gpu-validation-pytest.xml`, `gpu-route-browser-current/summary.json`, `pipeline-contract.log`입니다.
- CUDA 캐시 상한과 기존 체크포인트 경로를 포함한 관련 Python 검사 185개가 통과했습니다. 이후 Windows 커밋 여유를 추가한 경계 검사 9개가 통과했고, 기준선과 최종 소스의 단계별 계산 계약이 모두 일치했습니다. 근거는 `allocator-validation.xml`, `host-commit-test.xml`, `allocator-final-compatibility.log`입니다.
- Windows 커밋 여유를 검사하는 CUDA 표본은 20GiB 할당기 상한에서 운영체제 커밋 여유가 약 14.21GiB일 때 큰 자료를 mmap 경로로 돌렸습니다. 같은 입력·시드의 8GiB 실행과 3번째 갱신의 ONNX가 일치했습니다. 직접 복사를 적용한 최신 소스로 wheel과 sdist를 빌드했고, 별도로 설치한 wheel에서 `korean_openwakeword sample`을 확인했습니다. 근거는 `gpu-latest-host-aware-20gib.log`, `gpu-latest-host-aware-8gib.log`, `direct-release-build.log`, `direct-release-wheel-sample.log`입니다.
- 편집과 자료 준비 중에 시작한 앞선 전체 검사는 2,823개 통과, 4개 실패, 7개 생략이었습니다. 실패 2개는 실행 중 소스가 바뀌어 Studio가 요청을 거부했고, 나머지 2개는 로컬 HTTP와 Windows 실행기 대기 시간 초과였습니다. 네 사례 모두 개별 재검사에서 통과했습니다. 전체 회귀는 수정된 코드를 고정한 배포 사본에서 대용량 시간 비교와 겹치지 않게 실행합니다. 근거는 `gpu-full-pytest.xml`, `regression-recheck.xml`, `preflight-clean-recheck.xml`, `windows-console-recheck.xml`, `verified-prefix-full-tests.log`입니다.
- 두 조건의 전체 Studio 재실행은 기존 음원 승인과 새 실행의 승인 대상을 구분해 진행합니다. 기존 공유 아카이브의 후보 파일 49.84GB와 검사 폴더의 가용 공간을 확인했습니다. 새 작업에 연결하기 전에 기존 영수증의 SHA-256을 파일별로 대조하고, F 드라이브의 격리된 재실행 폴더에서 사본의 해시를 다시 확인합니다. 근거는 `end-to-end-replay-inputs.json`, `end-to-end-archive-integrity.jsonl`, `Stage-VerifiedReplayDownloads.ps1`입니다.
- 다음 변경은 GPU 메모리에 적재할 수 있는 공식 Generic 특징에만 적용합니다. 기준선은 전체 파일 검증 후 같은 자료를 GPU 캐시에 다시 읽습니다. 비교 경로는 같은 파일을 순서대로 한 번 읽으면서 SHA-256·유한값 검사와 GPU 적재를 함께 처리하고, 검증이 끝난 뒤에만 학습에 내보냅니다. 보관 자료 실제 구간에서 두 경로를 교차 실행하며 GPU에 올라간 FP16 바이트를 대조합니다.
- 보관 Generic 파일의 1.006GB 구간 4개를 두 경로로 교차 실행했습니다. 기존 검증 후 적재는 합계 8.952초, 검증 중 적재는 6.323초였고 모든 구간의 GPU FP16 바이트가 원본과 일치했습니다. 이 결과는 구간 비교이며 17.28GB 전체 학습 단계의 시간 비교를 별도로 진행합니다. 근거는 `verified-cache-priming-crossover.jsonl`입니다.
- 공식 Generic 파일은 CUDA 할당 여유에 맞춰 검증 중 일부 또는 전체를 미리 적재합니다. 한 배치가 두 곳을 사용하면 행 위치를 복원해 기존 순서·중복 샘플·FP32 변환을 유지합니다. 변경된 파일 끝부분과 검증 중 일시정지를 검사했고, 실제 CUDA 직접 비교에서 캐시 적중·누락·중복 배치의 텐서가 일치했습니다. 관련 Python 검사 121개와 기존 특징·학습·Studio 계산 계약의 동일성을 확인했습니다. 근거는 `verified-prefix-pytest.xml`, `verified-prefix-contract.log`입니다.
- 같은 최신 소스를 쓰는 두 Chrome 재실행에 `친구야`와 동작 확인용 설정을 저장했습니다. 제한 검증은 작업자 그룹 커밋 16GiB와 PyTorch 8GiB, 높은 자원 검증은 26GiB와 20GiB를 사용합니다. 실제 Windows Job 한도를 적용한 격리 자료에서는 6개 작업자가 특징 추출부터 17개 음원 평가·내보내기까지 마쳤습니다. 관측 최대 Job 커밋은 3.48GiB, 학습의 PyTorch 예약 최대는 약 0.20GiB였습니다. 근거는 `formal-prefix-limited-browser-registration.json`, `formal-high-browser-registration.json`, `isolated-bounded-cuda-stages/stages.jsonl`입니다.
- 보관 자료에는 두 Qwen 고정 리비전, MIT RIR 270개, 선택 음악과 공통 평가 아카이브가 모두 있습니다. 기존 자료를 이동하지 않고 F의 재실행 폴더에 사본과 SHA-256을 준비합니다. 자료 사본 검증이 끝나면 같은 네 개의 실제 특징 자료에서 기존·신규 코드를 각 자원 조건으로 교차 실행합니다. 근거는 `archived-materials-preflight.json`, `end-to-end-staged-downloads.jsonl`, `end-to-end-staged-extras.jsonl`, `bound-training-crossover.log`입니다.
- CUDA 평가에서는 387개 실제 음원을 같은 배치로 기존·새 이력 배열·새 이력 배열·기존 순으로 처리했습니다. 네 번 모두 점수와 이벤트 바이트가 일치했고, 첫 실행을 제외하면 GPU 채점이 51.65~52.36초 사이로 새 배열의 시간 개선이 재현되지 않아 기존 구현을 유지합니다. 근거는 `cuda-evaluation-histories.jsonl`입니다.
- 초기 Chrome 도구 준비 시 Qwen 의존성 import가 120초를 초과했습니다. 그때 Windows Job 커밋은 각 실행에서 3.5GiB 미만이었습니다. 독립 프로세스에서도 `torch`·`torchaudio`에 약 1.8초, Qwen import 완료까지 149.5초가 걸렸습니다. import가 진행하면서 F 드라이브의 Python 의존성 파일을 읽는 것을 확인했습니다. 이후 최신 소스의 16GiB·26GiB 두 Chrome 작업에서 GPU 도구 준비가 각각 12.9·13.1초에 완료됐으며 두 작업 모두 자료 준비 직전에서 멈췄습니다. 근거는 `replay-tts-import-isolation.log`, `replay-tts-import-trace.log`, `formal-prefix-limited-browser-registration-frontend.json`, `formal-high-browser-registration-frontend.json`입니다.
- 검증과 캐시 부분 적재를 포함한 소스로 wheel과 sdist를 생성했고, 격리 설치에서 `python -m korean_openwakeword sample`을 통과했습니다. 설치한 파일의 특징 검증·학습·Studio 코드는 작업 트리와 일치했습니다. 근거는 `verified-prefix-build.log`, `verified-prefix-wheel-sample.log`입니다.
- F 드라이브의 재실행 폴더에 기본 자료 12개(49,842,939,072B)와 보조 자료 815개(9,437,022,849B)를 복사해 SHA-256을 대조했습니다. 제한 조건의 Chrome에서 283개 파일의 자료 준비를 시작했고, 약 30.96GB를 로컬에서 확인한 뒤 FSD50K 아카이브 영수증 비교에서 356초 만에 중단됐습니다. 두 FSD50K 분할 파일의 영수증에는 보관 폴더가 적혀 있고 복사본의 크기와 SHA-256은 영수증과 일치합니다. 수정 전 회귀 재현, 동일한 이름과 자료 해시를 가진 사본의 재사용, 불일치 거부, 기존 영수증 보존, Chrome 재시도 순서로 확인합니다. 근거는 `end-to-end-staged-downloads.jsonl`, `end-to-end-staged-extras.jsonl`, `formal-shared-materials-report.json`입니다.
- 높은 자원 조건에서도 345초 후 같은 영수증 오류를 재현했고, 수정 전 회귀 검사에서도 같은 오류가 발생했습니다. 자료 준비는 현재 파일의 크기·배포처 MD5·SHA-256·출처 URL을 대조합니다. 영수증의 파일명이 같으면 기록된 원래 폴더를 보존하며 검증한 사본을 사용합니다. 기존 계산 계약을 적용한 제한 조건의 Chrome 프로젝트에서 호환 업데이트와 자료 준비 재개를 확인했습니다. 근거는 `archive-receipt-before.xml`, `formal-shared-materials-report.json`, `formal-prefix-limited-browser-registration-data-retry-started.json`입니다.
- 제한 조건의 브라우저에서 두 FSD50K 분할 파일의 검증·재사용을 확인했습니다. 원본과 사본의 영수증은 모두 바이트 단위로 보존됐고, 수정 전후의 Studio 21개 단계 계산 계약이 일치했습니다. 관련 회귀 검사 3개도 통과했습니다. 이어지는 자료 연결 단계의 영수증 검사도 현재 파일 위치의 근거가 필요하므로 이 경계는 별도로 재현하고 검증합니다. 근거는 `formal-fsd-replay-receipts.json`, `archive-receipt-contract-comparison.json`, `archive-receipt-unit.xml`입니다.
- 자료 연결이 검증된 사본의 원래 영수증 경로를 다시 비교하는 오류를 작은 자료로 재현했습니다. 사본을 직접 검증할 때 현재 위치와 원래 영수증의 SHA-256을 함께 기록하고, 자동 연결은 이 근거를 읽습니다. 원래 위치의 자료와 영수증, 저장된 학습·평가 계약의 호환성을 다시 확인합니다. 근거는 `archive-receipt-lineage-before.xml`입니다.
- 자료 준비 수정의 관련 검사 108개와 자료 연결 수정의 관련 검사 78개가 통과했습니다. 자료 연결까지 포함한 소스도 기존 21개 단계 계산 계약과 일치했습니다. 실제 제한 조건 작업은 현재 자료를 끝까지 준비한 뒤 단계 경계에 멈추도록 요청했습니다. 검증된 자료 준비 결과를 보존한 상태로 연결 수정까지 적용하고 이어서 진행합니다. 근거는 `archive-receipt-after.xml`, `archive-receipt-lineage-after.xml`, `archive-receipt-lineage-contract-comparison.json`, `formal-prefix-limited-browser-registration-data-boundary-pause.json`입니다.
- 기존 코드가 실제 특징 자료 네 개로 CUDA 학습 40회와 ONNX 내보내기를 완료했습니다. 16GiB Job과 8GiB PyTorch 한도에서 관측한 최대치는 각각 3.16GiB와 약 214MiB였고, Generic 자료는 mmap으로 공급했습니다. 작업 시간 1,960.9초에는 같은 HDD에서 진행한 Chrome 자료 준비가 겹쳤습니다. 개선 코드의 첫 제한 조건 실행도 자료 준비 감독자가 바뀌는 동안 시작됐습니다. 두 결과는 산출물의 호환성 비교에 사용하고, 시간은 자료 준비가 끝난 뒤 두 경로 모두 다시 측정합니다. 근거는 `bound-training-baseline-limited/stage-summary.json`, `bound-training-crossover.log`입니다.
- 개선 코드도 같은 특징·시드로 CUDA 갱신 40회와 ONNX 내보내기를 마쳤습니다. Generic은 일부를 GPU에 적재했고 나머지 행은 mmap에서 읽었습니다. 작업자 그룹 커밋 최대 9.15GiB와 PyTorch 예약 최대 6.16GiB가 각각 16GiB와 8GiB 한도 안이었습니다. 기존과 새 모델의 ONNX SHA-256 및 1·40번째 체크포인트의 가중치·optimizer·sampler·난수 상태가 일치했습니다. 보관된 완료 프로젝트는 읽기 전용으로 열어 두 원본 영수증과 작업 기록의 해시 보존을 확인했습니다. 근거는 `bound-training-prefix-limited/stage-summary.json`, `bound-training-partial-comparison.json`, `archived-publisher-readonly.json`입니다.
- Windows 제한 환경에서 학습 캐시 계획이 시스템 전체 커밋 여유와 현재 작업자에 적용된 한도를 얼마나 정확히 구분하는지 확인합니다. 실제 Job과 CUDA에서 현재 계획이 계산한 용량을 먼저 저장합니다. 한도가 더 작은 경우에는 Job의 과거 최대 커밋을 이용해 보수적인 여유를 구하고, 캐시 선택과 그 근거만 바꾼 뒤 동일 입력의 CUDA 산출물을 다시 비교합니다. [Job 한도 조회](https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-queryinformationjobobject) · [커밋 한도와 관측 최대치](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information)
- RTX 4090과 PyTorch 상한 8GiB로 실행한 4GiB Job 표본에서 기존 계획은 캐시 6GiB를 허용했습니다. Job의 관측 최대 커밋 약 2.18GiB를 반영하면 추가 커밋 여유는 약 1.82GiB이므로 학습 작업용 2GiB를 남기기 위해 수정 후보는 캐시를 끕니다. 16GiB Job 표본에서는 PyTorch 상한에 따른 캐시 6GiB가 유지됐습니다. 학습·입력 공급 관련 검사 39개가 통과했습니다. 근거는 `probe-gpu-cache-job-before.json`, `probe-gpu-cache-job-after.json`, `probe-gpu-cache-job-16g.json`, `job-cap-pytest.xml`입니다.
- 4GiB 격리 작업에서 CUDA 특징 추출, 캐시 없는 CUDA 학습, 모델 묶음, 평가 자료 준비를 마쳤습니다. 학습 중 최대 커밋은 3.09GiB였습니다. 첫 CUDA 평가 요청은 세션을 준비하던 중 기존 120초 도구 확인 한도에 걸렸고 그때의 최대 커밋은 3.26GiB였습니다. 동일한 모델·입력·자원 한도에서 평가 요청만 따로 재실행해 확인합니다. 근거는 `job-cap-isolated-stages/stages.jsonl`, `job-cap-isolated-stages/request-evaluation/result.json`, `job-cap-isolated-evaluation-retry.log`입니다.
- 같은 4GiB 조건에서 재시도한 CUDA 평가 17개 음원과 결과 내보내기가 완료됐습니다. 여섯 단계의 최대 Job 커밋은 3.48GiB였습니다. 기존 16GiB 실행과 비교해 모델 3개 ONNX, 체크포인트의 학습 상태, 평가 점수 배열 및 오탐·미탐 집계가 일치했습니다. Studio 21개 단계 계산 계약도 동일했습니다. 이 검사는 작은 격리 자료에서 캐시와 mmap 공급 경로의 동일성을 확인한 결과입니다. 근거는 `job-cap-isolated-comparison.json`, `job-commit-contract-comparison.json`입니다.
- 실행 중인 제한 조건의 자료 준비가 끝나고 교체한 Studio 서버를 확인한 뒤 커밋 한도 수정을 작업 트리에 적용하도록 설정했습니다. 고자원 CUDA 비교, 제한 조건의 순차 재측정, 최종 배포 빌드와 전체 회귀 검증은 이 소스로 실행합니다. 근거는 `job-commit-apply.log`, `final-adaptive-validation.log`입니다.
- 제한 조건의 Chrome 자료 준비가 55분 12초에 완료됐습니다. Studio의 호환 업데이트로 자료 검수를 다시 시작했고, 영수증 경로와 CUDA 캐시 수정을 작업 트리에 반영했습니다. 제품 코드와 두 회귀 검사 파일의 SHA-256을 검증 사본과 대조했습니다. 각 조건에서 자료 연결을 마친 뒤 Chrome 화면으로 기준 목소리 후보를 생성합니다. 두 조건의 CUDA 생성과 학습 시간 비교는 차례로 실행합니다. 근거는 `formal-lineage-materials-report.json`, `formal-prefix-limited-browser-registration-lineage-resumed.json`, `job-commit-applied.json`입니다.
- 제한 조건의 자료 검수는 62.0초, 자료 연결은 263.8초에 완료됐습니다. 공통 평가 자료 약 30.08시간이 연결됐고 부족한 자료가 없었습니다. Chrome에서 다음 단계로 갈 수 있는 상태를 확인했고, 고자원 조건은 호환 업데이트를 적용해 자료 준비를 재개했습니다. 근거는 `formal-lineage-materials-report.json`과 두 Chrome 재실행 작업의 `workflow.json`입니다.
- 적용한 소스의 허용 목록에 있는 397개 파일로 wheel과 sdist를 빌드했습니다. 격리 설치한 wheel에서 동봉 모델 명령 `korean_openwakeword sample`이 실행됐고, 네 수정 모듈의 SHA-256이 작업 트리와 일치했습니다. 근거는 `job-commit-release-inventory.json`, `job-commit-release-evidence.json`, `job-commit-release-wheel-sample.json`입니다.
- 적용한 작업 트리에서 Windows Job과 영수증 회귀 검사 3개, Node 화면 계약 10개가 통과했습니다. Chrome 1280px에서 제한 조건의 자료 연결 완료 뒤 `다음`으로 진행했습니다. 근거는 `job-commit-promotion-pytest.xml`, `job-commit-browser/summary.json`, `formal-prefix-limited-browser-registration-reference-started.json`입니다.
- 보관한 완료 실행의 20개 단계와 시도 영수증 32개를 읽기 전용으로 검증했습니다. 생성부터 완료까지 14시간 54분 24초였고, `running` 상태 합계는 6시간 42분 46초였습니다. 후자는 생성·평가 등 단계 실행 시간이며 전자는 일시정지·오류·검수 대기까지 포함합니다. 실제 CUDA 평가 48,137개 세션의 모델별 오탐·미탐과 입력 해시를 별도로 저장했습니다. 보관 실행의 RAM·VRAM 최대치 표본은 확보되지 않아 같은 조건을 비교하는 지표에 포함하지 않습니다. 근거는 `archived-workflow-baseline.json`입니다.
- 두 자원 조건에서 기존 기준 음원과 Qwen 복제 모델을 고정해 CUDA의 eager와 자동 선택 경로를 비교했습니다. 모델 적재와 프롬프트 준비, 첫 호출, 반복 단일 호출을 구분해 기록하고 같은 시드의 PCM과 난수 상태를 대조했습니다. 순서대로 실행하면서 파일 캐시 상태가 달라졌고, 모델 적재에는 고자원 Chrome 작업의 자료 읽기가 겹쳤습니다. Studio의 네 음원 동시 생성 처리량은 실제 웹 작업에서 별도로 측정합니다. 근거는 `bounded-clone-policy.log`, `bounded-clone-policy-comparison.json`입니다.
- 보관 실행과 제한 조건의 자료 연결 영수증 및 평가 매니페스트를 검증했습니다. 소음 2,915개, 연속 비호출 음원 137개, 잔향 80개의 저장 해시와 순서가 일치했습니다. 비호출 스트림의 발급 ID는 작업 폴더에 묶인 입력 계약을 포함해 달랐고, PCM 해시와 각 원본 구간은 일치했습니다. Generic 특징 5,625,000행의 해시와 공통 평가 분량도 일치했습니다. 근거는 `formal-limited-material-semantic-comparison.json`입니다.
- 보관 실행과 제한 조건의 학습 지원 자료도 대조했습니다. 한국어 비호출 1,981행, 소음 943행, 잔향 270행에서 원본 식별자와 음원 해시, 사용 구간, 행 순서가 일치했습니다. 새 호출어와 유사어 음원은 두 Chrome 작업의 생성 뒤 별도로 확인합니다. 근거는 `formal-limited-material-semantic-comparison.json`입니다.
- 16GiB Job과 PyTorch 8GiB 조건의 Qwen 복제 표본에서 자동 경로가 CUDA 그래프를 채택했습니다. 같은 프롬프트와 난수 시드로 반복 호출 세 쌍을 비교했을 때 중앙값은 eager 2.390초, 자동 경로 0.373초였습니다. PCM·기술 검사·난수 상태가 모두 일치했습니다. 모델 적재와 프롬프트 준비는 286.1초, 그래프 자격 확인 추가 시간은 4.06초였습니다. 관측 최대 Job 커밋은 13.77GiB, PyTorch 예약은 4.43GiB였습니다. 근거는 `bounded-clone-limited/summary.json`입니다.
- 26GiB Job과 PyTorch 20GiB 조건도 같은 CUDA 그래프 경로를 선택했습니다. 반복 단일 호출 중앙값은 eager 2.047초, 자동 경로 0.359초였으며 관측 최대 Job 커밋은 13.79GiB, PyTorch 예약은 4.43GiB였습니다. 두 자원 조건의 첫 호출과 세 반복 표본에서 PCM·기술 검사·난수 상태가 일치했습니다. 근거는 `bounded-clone-high/summary.json`, `bounded-clone-policy-comparison.json`입니다.
- 고자원 조건이 공통 평가 음원을 준비하는 동안 제한 조건의 기준 목소리 생성을 먼저 시작했습니다. Chrome 1280px에서 `업데이트 적용`, `다음`, `시작`을 차례로 눌렀고 최신 소스의 `references` 작업자가 실행 중임을 확인했습니다. 실제 RTX 4090 작업자는 16GiB Job 커밋 한도와 PyTorch 8GiB 할당 한도를 적용했습니다. 두 작업이 같은 HDD를 사용하는 구간은 따로 기록하며 학습 시간 비교는 두 CUDA 생성 작업이 끝난 뒤 시작합니다. 근거는 `formal-prefix-limited-browser-registration-reference-started.json`, `formal-reference-overlapped-start.log`입니다.
- 제한 조건에서 완료한 첫 6개 분류의 기준 목소리 30개를 대상으로 WAV와 생성 영수증을 읽어 검증했습니다. 후보 생성과 청취·선택은 별도 상태로 저장됩니다. 근거는 `formal-limited-reference-progress-audit.json`입니다.
- 새로 연 Chrome 1280px에서 제한 조건의 생성 작업으로 복귀했습니다. 완료한 12개 분류와 실행 중인 작업자가 같은 프로젝트에 표시됐습니다. 근거는 `formal-prefix-limited-browser-registration-reference-running-observed.json`입니다.
- 고자원 조건의 자료 준비는 44분 59초, 검수는 13.0초, 연결은 255.2초 걸렸습니다. 자료 준비 끝부분과 연결에는 제한 조건의 기준 목소리 생성이 겹쳤습니다. 제한 조건과 마찬가지로 공통 평가와 학습 지원 자료의 원본·음원 해시·행 순서, Generic 5,625,000행의 해시가 보관 실행과 일치했습니다. 근거는 `formal-high-material-semantic-comparison.json`, 고자원 Chrome 재실행 폴더의 `.studio/workflow.json`입니다.
- 제한 조건의 RTX 4090에서 기준 목소리 후보 100개를 19분 14.4초에 생성했고, 검수 화면 준비에 8.4초가 걸렸습니다. 실제 Job 커밋은 최대 13.83GiB(한도 16GiB), PyTorch 예약은 최대 6.17GiB(한도 8GiB)였습니다. 20개 분류의 WAV와 생성 영수증을 검증했고 Chrome에서 첫 분류의 재생 가능한 후보 5개를 확인했습니다. 근거는 `formal-reference-workflow-report.json`, `formal-limited-reference-completion-audit.json`, `formal-prefix-limited-browser-registration-reference-review-observed.json`입니다.
- 보관 실행의 동일 VoiceDesign 모델은 초기 후보 100개를 단일 호출로 생성하는 데 37분 51.1초 걸렸습니다. 이번 제한 조건에서는 네 후보를 묶는 경로로 78개, 첫 단일 호출로 20개, 재시도로 2개를 만들었습니다. 두 실행 모두 WAV와 생성 영수증을 검증했습니다. 분류와 후보 수는 같고 새 난수 시드로 실행했으므로 고정 입력의 동일 조건 시간 비교에서 제외합니다. 근거는 `reference-stage-comparison-limited.json`입니다.
- 전체 웹 검증용 기준 목소리는 후보 번호 순서대로 각 학습용 분류에서 2개, 공통 평가용 분류에서 3개를 선택합니다. 제한 조건에서 Chrome으로 50개를 선택하고 19개 분류를 확정했습니다. 마지막 분류는 다음 GPU 작업과의 동시 실행을 피하기 위해 확정 직전에 저장했습니다. 선택 기록에서 번호와 수량을 확인했고 청취 기록은 0개였습니다. 근거는 `formal-limited-reference-selections-audit.json`입니다.
- 고자원 조건의 기준 목소리 후보 100개 생성은 11분 57.9초였고, 관측 최대 Job 커밋은 13.83GiB, PyTorch 예약은 5.70GiB였습니다. 네 후보를 묶는 경로로 79개, 첫 단일 호출로 20개, 재시도로 1개를 만들었습니다. 고자원·제한 조건 모두 같은 묶음 경로를 사용했으며 실행 시점과 파일 캐시 상태도 달랐습니다. 근거는 `reference-stage-comparison-both.json`입니다.
- 두 Chrome 프로젝트에서 같은 번호 순서로 검증용 기준 목소리 50개를 확정하고 `시작`으로 CUDA 호출어 샘플을 만들었습니다. 제한 조건은 162.1초, 고자원 조건은 102.6초에 끝났습니다. 양쪽 모두 서로 다른 네 목소리를 하나의 CUDA 호출로 처리하는 경로를 사용했고, 각각 50회 시도에서 파일 기술 검사 50개를 통과했습니다. 관측 최대 Job 커밋은 두 조건에서 각각 13.90GiB, PyTorch 예약은 5.74·6.07GiB였습니다. 기준 목소리는 새로 생성된 음원이며 파일 캐시 상태도 다릅니다. 근거는 `formal-limited-reference-selections-final-audit.json`, `formal-high-reference-selections-final-audit.json`, 두 검증 프로젝트의 작업 영수증과 `replay-resources`입니다.
- 두 Chrome 프로젝트에서 각각 50개 샘플의 실제 자동 재생을 완료하고 브라우저의 기본 자동 판정 흐름을 진행했습니다. 검증 목적으로 음소거해 재생했으며 사람이 발음을 판정한 결과로 사용하지 않습니다. 두 프로젝트가 호출어 본생성 `시작`에서 대기하는 것을 확인했고 재생 기록의 영수증 SHA-256을 대조했습니다. 근거는 `formal-both-pilot-playback-audit.json`입니다.
- 같은 프롬프트에서 호출어 32개를 합성하는 별도 GPU 비교를 시작했습니다. 실제 브라우저 작업과 GPU를 차례로 사용합니다. PyTorch 8GiB의 첫 관측에서 순차 호출 19.73초, eager 묶음 25.61초, 그래프 선택을 포함한 묶음 12.35초였습니다. 두 묶음 경로의 모든 PCM·기술 검사·종료 판단은 같았으며 PyTorch 예약 최대는 각각 4.85·5.63GiB였습니다. 순차와 묶음은 난수 소비 방식이 다르고, 수치는 프롬프트 적재를 제외한 8묶음 합계입니다. 20GiB와 추가 5GiB 상한에서 같은 조건을 대조합니다. 근거는 `bulk-clone-limited-scalar/summary.json`, `bulk-clone-limited-eager-batch/summary.json`, `bulk-clone-limited-auto-batch/summary.json`입니다. [Qwen 복제와 묶음 처리 예제](https://github.com/QwenLM/Qwen3-TTS/blob/main/examples/test_model_12hz_base.py) · [PyTorch 2.8 CUDA 그래프](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-graphs)
- 20GiB에서 같은 세 경로의 합성 시간은 19.28·25.74·12.02초였습니다. 추가 5GiB 상한에서는 20.08·25.91·31.27초였으며 자동 묶음 경로는 그래프 캡처 중 할당 한도에 도달해 eager로 전환했습니다. 두 묶음 경로는 세 조건에서 각각 32개를 모두 만들었고 같은 시드의 PCM·기술 검사·종료 판단이 일치했습니다. 캡처 시도를 피할 수 있도록 허용 메모리를 먼저 확인하는 개선의 기준선으로 사용합니다. 순차 경로 선택은 합성 순서와 기존 재개 기록을 함께 검증합니다. 근거는 `bulk-clone-comparison-limited-high-memory-boundary.json`입니다.
- 첫 CUDA 묶음 그래프가 eager 묶음보다 PyTorch 예약을 800MiB 더 사용한 관측을 바탕으로, 첫 캡처 직전에 실제 VRAM과 할당기 여유를 모두 조회하는 후보를 격리했습니다. 1GiB 여유가 없으면 이미 생성한 eager 묶음을 그대로 쓰고 제한 요인을 남깁니다. 장치와 할당기 경계 검사를 통과했습니다. 같은 입력의 실제 GPU 5·8·20GiB 대조는 학습 시간 비교 뒤에 검증하고 결과를 본 뒤 반영 여부를 결정합니다. 근거는 `bulk-clone-capture-margin-candidate/boundary-test.json`입니다.
- 자료 처리와 합성을 마친 뒤 기존 특징 자료로 CUDA 학습 40회와 ONNX 내보내기를 네 번 더 실행했습니다. 고자원 조건의 기존 mmap은 31.67초, 부분 GPU 캐시는 173.93초였습니다. 제한 조건의 반복 실행은 각각 33.38초와 47.27초였습니다. 네 실행의 ONNX 해시는 같습니다. 고자원에서는 부분 캐시를 먼저 실행했고 제한 환경에서는 mmap을 먼저 실행했으므로 파일 캐시 상태가 달랐습니다. 이 짧은 실행에서 부분 캐시 준비 비용을 회수하지 못한 점을 확인했습니다. 실제 학습 길이와 저장장치 읽기 비용의 영향을 별도로 실측합니다. 근거는 `bound-training-{baseline-high,prefix-high,baseline-limited-repeat,prefix-limited-repeat}/stage-summary.json`입니다.
- 합성의 메모리 확인 후보를 실제 GPU에서 확인한 뒤, 보관 실행의 승인된 학습용 호출어 1,000개에 동일한 소음·잔향·증강을 사용해 특징 추출을 비교합니다. 순차 처리, 전처리 선행, GPU 추론과 체크포인트 쓰기 중첩의 세 가지를 시험합니다. 16GiB Job·논리 코어 4개와 26GiB Job·논리 코어 16개에서 초기화·증강 대기·CUDA 추론·지속 저장을 나눠 기록하고, 특징 파일과 증강·체크포인트 해시가 일치하는지도 확인합니다. 근거는 `measure_feature_flow.py`, `formal-feature-flow-trials.log`입니다.
- 특징 추출 비교가 끝나면 두 자원 조건에서 기존 mmap과 부분 GPU 캐시로 각각 한 시드의 실제 동작 확인용 길이인 10,000회 CUDA 갱신을 실행합니다. 각 실행 직전에 같은 17.28GB 원본 배열의 SHA-256을 검증하며 읽는 시간은 별도로 기록합니다. 원본 배열은 복사하지 않고 네 검증 작업은 기존 2개 체크포인트 작업의 용량으로 약 64MB를 예상했습니다. 확인한 F 여유는 약 1.09TB입니다. 전체 처리 시간과 1·10,000회 체크포인트의 동일성을 확인합니다. 근거는 `Run-FullWorkloadTrainingTrials.ps1`, `formal-full-workload-training.log`입니다.
- 두 재실행의 공통 평가 자료 준비 영수증에는 각각 2,918개 구간과 같은 WAV·PCM 해시가 기록됐습니다. 행 순서와 원본 구간도 같고 출력 경로 필드만 달라, 두 프로젝트가 각각 기록한 PCM 약 3.46GB는 중복입니다. 원본을 다시 검증한 3개 구간도 재정규화 결과가 영수증의 WAV·변환·기술 검사와 일치했습니다. 프로젝트별 누출 검사와 자료 채택을 유지하면서, 같은 원본 해시와 구간·변환 계약으로 정규화한 파일을 재사용하는 대안을 검증합니다. 근거는 `normalized-material-reuse-samples-v2/summary.json`입니다.
- 공통 평가 정규화 후보는 원본 SHA-256, 원본 프레임 범위, 변환 코드와 라이브러리 버전으로 WAV를 묶습니다. 격리 표본 3개에서 첫 변환·저장은 합계 0.094초, 기존 WAV를 해시로 확인한 재사용은 0.030초였고 WAV·PCM·기술 검사 결과가 일치했습니다. 저장본을 바꾸면 재사용을 거부했습니다. 같은 디스크에서 회귀 검사도 진행 중이므로 이 수치를 자료 준비 전체의 단축 시간으로 환산하지 않습니다. 근거는 `shared-normalization-candidate/summary.json`입니다.
- 실제 원본 구간 8개로 자료 준비 진입점을 실행했습니다. 새 두 프로젝트가 서로 다른 준비 영수증을 기록하면서 같은 정규화 WAV를 사용했고, 기존 코드와 음원 해시·유효 비호출 시간·기술 검사 결과가 일치했습니다. 이전 준비 영수증과 파일 경로는 그대로 재개됐습니다. 동시 생성에서 하나의 저장본만 공개됐고 쓰기 중단 뒤 재개와 손상된 캐시 거부를 확인했습니다. 검증한 소스를 작업 트리에 반영했고 관련 검사 38개를 다시 통과했습니다. 이전 릴리스와 21개 단계 계산 계약이 일치했습니다. 실제 30시간 반복 비교는 남아 있습니다. 근거는 `normalized-material-integration-candidate/integration-proof-v2/summary.json`, `shared-normalization-applied-pytest.xml`, `shared-normalization-contract-parity.json`입니다.
- 평가에서는 CUDA가 현재 묶음을 채점하는 동안 지원 스레드가 다음 PCM 묶음 하나를 미리 읽는 후보를 격리했습니다. 긴 연속 음원은 기존 방식으로 스트리밍합니다. 모의 채점기와 실제 WAV 7개로 원래 묶음 경계, 점수·이벤트 순서, 스트리밍, 확정된 경계에서의 중단·재개가 유지되는지 확인했습니다. 메모리에서는 다음 PCM 묶음 하나를 추가로 보관하므로 실제 CUDA 점수와 시간·메모리는 별도로 확인합니다. 근거는 `gpu-evaluation-prefetch-candidate/pcm-group-contract-proof-v2/summary.json`입니다.
- 공유 정규화 직전 배포 소스의 전체 Python 회귀 검사는 2,841개 통과·7개 생략에 25분 4.3초 걸렸습니다. 생략은 선택 음원, 별도 CUDA 검증 및 Windows 심볼릭 링크 권한 조건이었습니다. 공유 정규화 반영본에는 앞의 관련 검사 38개와 계산 계약 대조를 적용했습니다. 전체 회귀 검사가 끝난 뒤 실제 GPU의 합성 메모리 개선 비교가 시작됐습니다. 근거는 `job-commit-full-pytest.xml`, `formal-capture-margin-candidate-verify.log`입니다.
- 첫 5GiB 실제 CUDA 후보 실행은 PyTorch 추가 할당 여유 약 412MiB를 감지하고 그래프 캡처를 건너뛰었습니다. 32개 PCM·기술 검사·종료 판단이 이전 실행과 일치했고 정상 완료했습니다. 관측 PyTorch 최대 예약은 5.00GiB에서 4.85GiB였습니다. 당시 합성 합계는 31.27초와 48.44초였고 모델·프롬프트 적재와 후속 eager 합성 시간도 달랐으므로 단축으로 판단하지 않습니다. 근거는 `bulk-clone-capture-margin-candidate/memory-boundary/summary.json`입니다.
- 8·20GiB 조건에서는 그래프를 계속 선택했습니다. 세 조건 모두 32개 PCM·기술 검사·종료 판단이 기존 경로와 일치했고 Job·PyTorch 상한을 지켰습니다. 첫 캡처의 메모리 확인을 작업 트리에 반영했고 관련 검사 116개와 기존 21개 단계 계산 계약 대조를 통과했습니다. 첫 캡처 시 할당 실패를 피하는 동작을 채택했고 시간 이득의 판단은 같은 실행 순서로 다시 대조합니다. 근거는 `bulk-clone-capture-margin-candidate/actual-cuda-comparison.json`, `capture-margin-contract-parity.json`, `capture-margin-applied-pytest.xml`입니다.
- 특징 추출은 실제 호출어 1,000개와 동일한 증강 조건에서 여섯 번 실행했습니다. 준비 검사·CUDA 초기화를 제외한 처리 시간은 제한 조건에서 순차 3.230초, 현재 전처리 선행 2.193초, 쓰기 중첩 2.188초였고 고자원 조건은 각각 3.142·2.263·2.552초였습니다. 특징·증강 저널·체크포인트 해시가 전부 같았고 최대 Job 커밋은 2.78GiB 미만이었습니다. 두 조건에서 순차보다 빨랐던 현재 전처리 선행 방식을 사용합니다. 쓰기 중첩의 추가 이득은 재현되지 않았습니다. 근거는 `formal-feature-flow-comparison.json`입니다.
- 10,000회 학습 비교 뒤 실제 CUDA 평가의 순차 입력과 다음 PCM 묶음 선행 읽기를 두 Job 상한에서 교차 실행합니다. 보관된 모델과 학습에서 분리한 동일 Development 표본을 사용하고 점수 배열·오탐/미탐 집계·체크포인트 경계·최대 메모리를 대조합니다. 연속 비호출 음원을 층별로 두 개씩 골라 두 경로의 시작 조건을 고정합니다. 근거는 `measure_evaluation_pcm_routes.py`, `formal-evaluation-pcm-trials.log`입니다.
- 새 소스로 두 Chrome 검증 서버를 바꾸고 호출어 본생성 대기 화면에서 업데이트를 적용했습니다. 제한·고자원 프로젝트의 설정·입력·작업 이력과 검수 결과가 이전 워크플로와 같고, 완료 및 시도 영수증 10개와 11개의 SHA-256이 일치했습니다. 새 구현으로 다시 열었을 때 두 프로젝트의 `시작` 버튼이 활성화됐습니다. 근거는 `formal-shared-capture-browser-rollout.json`, `formal-shared-capture-rollout-preservation.json`입니다.
- 네 10,000회 실행에서 ONNX와 1·10,000회 체크포인트가 모두 일치했습니다. 제한 조건은 mmap 110.66초, 부분 GPU 캐시 123.07초였고, 고자원 조건은 각각 109.94·78.13초였습니다. 제한 조건에서는 Generic 부분 적재가 남은 할당 여유를 써서 호출어·유사어·한국어 비호출 배열도 mmap으로 공급됐습니다. 고자원에서는 세 소형 배열도 GPU에 남았습니다. 고자원 mmap 실행 중 두 Chrome 프로젝트 업데이트가 완료됐으므로 약 31.8초 차이는 통제 반복 전 잠정치입니다. 근거는 `bound-training-full-workload-comparison.json`과 두 프로젝트의 마이그레이션 영수증입니다.
- 대안 검증은 호출어 32개, 특징 추출 1,000개, 학습 CUDA 갱신 40회 같은 단계별 표본으로 시작합니다. 캐시 적재 비용과 긴 학습에서의 효과를 구분해야 할 때만 기존 네 특징 배열과 시드 하나를 사용해 10,000회로 늘렸습니다. 두 웹 실행은 목표의 전체 검증을 위해 별도로 관리합니다.
- 같은 Development 음원 854개와 모델을 CUDA로 평가했습니다. 제한 조건에서 순차 97.93초·선행 읽기 87.53초, 고자원에서는 각각 112.12·112.70초였습니다. 실제 PCM 디코딩 합계는 0.21~0.33초였고 제한 조건의 GPU 채점 및 초기화 시간도 달랐습니다. 네 실행 모두 점수·평가 집계와 체크포인트 경계 14개가 일치했습니다. 일관된 시간 이득이 확인될 때까지 현재 순차 입력을 유지합니다. 근거는 `formal-evaluation-pcm-comparison.json`입니다.
- 제한 조건의 10,000회 결과에 따라 기존 호출어·유사어·한국어 비호출 배열을 먼저 검증·적재한 후, 남은 실제 메모리로 Generic 캐시를 계획하도록 바꿨습니다. 계획한 Generic 추출 횟수가 적재 가능한 부분의 행 수보다 적으면 Generic의 순서 정렬 mmap을 사용합니다. 기존 특징 배열의 일부와 실제 CUDA 배치 8개로 작은 검증을 실행했습니다. 이전 방식은 보조 배열도 디스크에서 읽었고, 새 방식은 세 보조 배열을 GPU에 적재했습니다. 긴 작업의 부분 캐시와 짧은 작업의 mmap 양쪽에서 특징과 레이블 바이트가 일치했습니다. 근거는 `training-cache-priority-candidate/small-cuda-proof/summary.json`입니다.
- 두 환경 중 제한 환경에서 Chrome의 `시작`으로 호출어 본생성을 실행했습니다. 실제 RTX 4090 작업자는 16GiB Job·8GiB PyTorch 한도에 묶였으며, 목표는 학습용 1,000개와 공통 평가용 2,000개입니다. 근거는 제한 검증 프로젝트의 `.studio/workflow.json`과 `replay-resources`입니다.
- 제한 웹 실행이 첫 실제 본생성 묶음에서 메모리 여유를 확인해 CUDA 그래프를 선택했습니다. 콜드·웜 경로의 PCM과 종료 판단이 검증됐고, 22:14 시점에 학습용 파일 검사 193개가 통과했습니다. 학습 캐시 우선순위를 반영한 작업 트리에서는 관련 CPU 회귀 검사 19개 및 기존 21개 단계 계산 계약 대조를 통과했습니다. 실제 CUDA 배열·레이블 대조는 앞의 8개 배치 비교에서 확인했습니다. 근거는 `formal-limited-positives-live-audit.json`, `cache-priority-applied-pytest.xml`, `cache-priority-contract-parity.json`입니다.
- 제한 웹 실행은 학습용 음원 286개가 기술 검사를 통과한 시점에 중단됐습니다. 첫 여섯 목소리의 자격 확인을 마친 뒤 다음 CUDA 묶음에서 일반 `RuntimeError` 형태의 메모리 부족이 기록됐습니다. 기존 전환 조건은 PyTorch의 전용 예외만 인식해 CUDA 그래프 풀을 계속 보유했습니다. 이후 일반 묶음과 단건 재시도에서도 메모리 부족이 이어졌습니다. 이전 승인과 저장된 원본 후보 저널을 보존하고, 별도 폴더에서 보관한 프롬프트와 작은 묶음으로 그래프 해제·시드 보존·메모리 상한을 확인한 뒤 웹에서 재개합니다. 근거는 작업 `7cbed81c332442f6afae3058ebecb1cf`의 `output.log`, 제한 검증 프로젝트의 `runtime/tts_execution.json`과 생성 저널입니다.
- 실제 웹 작업에 쓰인 호출어와 목소리 프롬프트 10개에서 두 묶음씩 뽑아, 16GiB Job과 8GiB PyTorch 상한으로 같은 시드를 대조했습니다. 수정 경로는 다섯 번째 목소리에서 PyTorch 할당 여유가 1GiB보다 작아지자 보유한 그래프를 해제했습니다. 그 묶음 전후 PyTorch 예약은 7.0GiB에서 4.7GiB로 줄었습니다. 80개 PCM·기술 검사·종료 정보가 수정 전과 일치했고, CUDA 메모리 부족 예외 두 종류와 eager 재시도를 포함한 런타임 검사 40개 및 관련 회귀 검사 113개를 통과했습니다. 근거는 `graph-lifecycle-{old,new}-limited/summary.json`, `graph-lifecycle-unit-pytest.xml`, `graph-lifecycle-scope-pytest.xml`입니다.
- 새 배포 소스의 단계별 계산 계약 21개가 두 직전 배포와 일치했고 wheel과 sdist가 빌드됐습니다. Chrome에서 두 프로젝트에 업데이트를 적용한 뒤 제한 프로젝트의 후보 WAV 288개와 생성 저널의 SHA-256, 고자원 프로젝트의 영수증 11개와 설정·이력·검수 입력을 대조했습니다. 근거는 `graph-lifecycle-contract-parity.json`, `formal-graph-lifecycle-browser-rollout.json`, `formal-limited-positives-after-migrate.json`, `formal-graph-lifecycle-high-rollout-preservation.json`입니다.
- 같은 80개를 일반 CUDA 묶음으로만 생성한 대조도 PCM·기술 검사·종료 정보가 일치했습니다. 세 경로 모두 상한을 지켰습니다. 이전 자동·수정 자동·일반 경로의 합성 시간은 127.01·154.12·158.53초, PyTorch 최대 예약은 7.60·7.05·5.78GiB였습니다. 프롬프트당 두 묶음으로 제한한 검사이므로 전체 호출어 속도에는 환산하지 않습니다. 제한 Chrome에서 재개한 실제 작업은 PyTorch 여유 484MiB에서 그래프를 해제했고 기술 검사 통과 음원 298개를 확인했습니다. 기존 후보 WAV 288개와 저널 앞부분 해시가 보존된 채 새 결과가 추가됐습니다. 고자원 실행에는 같은 배포를 적용했고, 단일 RTX 4090에서 작업을 차례로 실행합니다. 설치한 wheel의 동봉 모델 명령도 통과했습니다. 근거는 `formal-graph-lifecycle-cuda-comparison.json`, `formal-limited-positives-after-resume.json`, `graph-lifecycle-release-wheel-sample.json`입니다.
- 두 실제 웹 실행에서 호출어와 규모 설정이 같음을 확인했습니다. 각 실행의 확정된 목소리 50개를 모두 SHA-256으로 확인했고, 두 실행 사이에 바이트가 같은 목소리는 없었습니다. 따라서 실제 웹 실행은 각 자원 조건에서의 완료와 선택 경로를 검증하며, 알고리즘별 속도와 결과 차이는 같은 음원·시드·배치를 사용한 단계별 실험으로 비교합니다. 근거는 `formal-reference-banks-cross-profile-parity.json`입니다.
- 평가에서 읽기 선행의 이득이 재현되지 않아 GPU 채점 자체를 검토했습니다. 기존 방식은 매 프레임의 특징 배열을 세 분류기에 따로 전달합니다. 입력 한 개와 기존 분류기 출력 세 개를 연결한 ONNX 후보에서 기존 노드 114개, 가중치 42개, 출력 순서가 유지됨을 확인했습니다. 보관 모델과 음원 192개로 같은 배치에서 CUDA 점수·집계·시간·메모리를 비교할 준비를 마쳤습니다. 제한 환경의 생성과 GPU가 겹치지 않는 시점에 실행합니다. 근거는 `evaluation-combined-classifier-candidate/structure-proof.json`, `Run-CombinedClassifierSmallTrials.ps1`입니다. [ONNX 그래프 조합 API](https://onnx.ai/onnx/api/compose.html) · [ONNX Runtime CUDA 옵션](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- 이번 배포 사본으로 웹 동작 계약 10개를 다시 통과했습니다. 같은 사본의 전체 Python 회귀 검사는 33분에 2,845개 통과·10개 생략으로 끝났습니다. 생략은 별도 CUDA 검사 4개, Windows 심볼릭 링크 권한 5개, 선택 참고 음원 1개입니다. CPU 회귀 검사와 같은 호스트에서 진행한 실제 생성 구간의 시간 해석에는 이 중첩을 고려합니다. 근거는 `graph-lifecycle-browser-contracts/summary.json`, `graph-lifecycle-full-pytest.xml`, `formal-limited-positives-recovery-live.json`입니다.
- 제한 Chrome 실행에서 학습용 호출어 1,000개가 1,004회 시도로 검사에 통과했습니다. 공통 평가용 생성에 들어간 뒤 Chrome에서 일시정지했고 작업자는 완료 음원을 저장한 뒤 정상 종료했습니다. 재개부터 이 저장 경계까지 최대 Job 커밋 13.98GiB, PyTorch 예약 7.71GiB로 각각 16GiB와 8GiB 상한을 지켰습니다. 이 구간의 소요 시간은 1,625.86초이며 학습용 나머지와 공통 평가용 시작을 포함합니다. 근거는 제한 검증 프로젝트 `replay-resources/1796045531374678800-positives-12776.json`과 작업 `f8aa1d441991415daeaa01a468b95bb2`의 `output.log`입니다.
- 평가용 음원 192개의 기존 세 세션과 단일 세션 후보를 CUDA에서 교차 실행했습니다. 네 번 모두 프레임 점수와 집계가 바이트로 같았고 체크포인트 경계도 64·128·192개로 일치했습니다. 기존·후보 시간은 제한 조건에서 82.66·79.65초, 고자원 조건에서 71.05·75.86초로 이득의 방향이 재현되지 않았습니다. 운영 평가에서는 기존 세 세션을 사용합니다. 비교가 끝난 뒤 제한 Chrome 프로젝트의 학습용 1,000개와 공통 평가용 16개가 저장된 경계에서 호출어 생성을 재개했습니다. 근거는 `formal-evaluation-head-small-comparison.json`, `formal-limited-positives-boundary-pause.json`입니다.
- 제한 조건의 학습용 생성 저널에 연결된 WAV 1,004개를 모두 SHA-256으로 확인했습니다. 기술 검사에 통과한 1,000개의 해시는 모두 달랐습니다. 공통 평가용 생성 재개 후 학습용 저널 전체와 먼저 저장한 공통 평가용 저널 앞부분의 해시가 일치했습니다. 새 작업자는 CUDA 그래프를 사용하다가 할당 여유가 줄어 일반 CUDA 묶음으로 다시 전환했습니다. 근거는 `formal-limited-positives-train-audit.json`, `formal-limited-positives-boundary-resume.json`입니다.
- 제한 Chrome에서 공통 평가용 2,000개가 완료됐습니다. 이 재개의 최대 Job 커밋은 15.41GiB, PyTorch 예약은 7.29GiB로 상한 이내였고 소요 시간은 3,115.49초였습니다. 공통 평가용 후보 WAV 2,007개와 완료 영수증의 SHA-256을 대조했습니다. 기술 검사에 통과한 공통 평가용과 학습용 음원 사이에 같은 WAV 해시가 없었습니다. 브라우저에서 두 묶음의 완료 표시와 본검수 단계 이동을 확인했습니다. 근거는 `formal-limited-positives-completed-audit.json`과 제한 검증 프로젝트의 `replay-resources/1796047529076360700-positives-4464.json`입니다.
- 전체 회귀에서 분리한 실제 CUDA 검사 4개를 별도로 통과했습니다. 입력 배열과 배치 전달 검사는 실제 CUDA에서 3개가 통과했습니다. 채점 검사는 첫 시도에서 CPU ONNX Runtime이 이미 로드돼 제품의 보호 조건에 걸렸습니다. GPU ONNX Runtime 경로를 처음부터 지정한 별도 프로세스에서는 같은 묶음·스트리밍 점수와 입력 해시 일치 검사를 통과했습니다. 근거는 `graph-lifecycle-cuda-regression.xml`, `graph-lifecycle-cuda-evaluation-test.xml`입니다.
- 제한 Chrome 프로젝트의 절차 검증에서는 대표 음원 50개를 순차 재생하고 제품의 재생 완료 자동 판정을 저장했습니다. 화면에서 제안한 유사어 8개를 검증 입력으로 사용했고 문구당 20개를 합성하는 작업을 시작했습니다. 첫 음원은 여러 목소리를 한 번에 처리하는 일반 CUDA 묶음으로 생성됐습니다. 근거는 제한 검증 프로젝트의 `review/positive_results.json`, `runtime/tts_execution.json`과 `hard_generation` 작업 기록입니다.
- 제한 Chrome의 유사어 160개가 모두 첫 시도에서 기술 검사를 통과했습니다. 전체가 네 목소리를 처리하는 CUDA 묶음으로 생성됐고 WAV 160개와 저널의 해시를 대조했습니다. 작업 시간 267.52초, 최대 Job 커밋 13.90GiB와 PyTorch 예약 6.38GiB로 기록됐습니다. 문구별 대표 8개를 Chrome에서 순차 재생하고 절차 검증의 자동 판정을 저장했습니다. 근거는 `formal-limited-hard-generation-completed-audit.json`과 제한 검증 프로젝트의 `replay-resources/1796050857024805000-hard_generation-14060.json`입니다.
- 제한 Chrome에서 증강·특징 추출을 시작했습니다. 재실행용 캐시에는 작업 트리의 기존 CUDA 실행 환경을 연결하지 않았기 때문에 최초 특징 추출에서 고정 버전의 wheel 패키지 약 1.03GB를 받아 설치했습니다. 설치 위치는 F 드라이브의 재실행 공용 캐시입니다. 최종 위치의 CUDA MatMul·Conv 검사와 완료 영수증을 확인했습니다. 두 검증 프로젝트가 같은 캐시를 가리키며 고자원 실행에서 재다운로드 없이 사용하는지 확인합니다. 근거는 `formal-shared-runtime-install.json`과 작업 `d6f0e1f559a84aaba83a3b90628e7f72`의 `output.log`입니다.
- 특징 추출의 각 역할이 전체 분리 검사를 반복하면서 같은 WAV를 다시 읽는 것을 확인했습니다. 실제 검증 프로젝트의 짧은 WAV 28개를 골라 분리 검사 세 번을 교차 비교했습니다. 기존에는 해시와 헤더를 각각 84번 읽었고, 한 작업에서 기존 파일 확인 결과를 공유하자 각각 28번 읽었습니다. 분리 검사 결과는 모두 같았고 크기와 기존 수정 시간을 맞춘 교체 파일도 거부했습니다. 다음에는 항목 수를 제한한 공유 검증을 Studio 특징 추출에 적용하고, 새 작업의 재검증과 기존 특징 계약을 확인합니다. 근거는 `feature-audit-reuse-small/summary.json`입니다.
- 한 CUDA 특징 추출 작업에서 WAV 확인 결과를 최대 16,384개까지 공유합니다. 역할별 원본 승인과 학습·평가 분리 검사는 각각 실행합니다. 실제 학습용·한국어 비호출·유사어 음원 12개와 세 소음 범주를 사용한 CUDA 비교에서 특징 배열, 증강 저널과 기존 특징 계약 바이트가 같았고 해시 읽기는 111회에서 57회로 줄었습니다. 배포 소스 대비 Studio 계산 계약 21개도 동일했습니다. 근거는 `formal-feature-audit-cuda-comparison.json`, `formal-feature-audit-contract-parity.json`입니다.
- 제한 Chrome의 실제 특징 추출은 일반 비호출 기존 배열 5,625,000행을 확인하고 한국어 비호출 1,981행·호출어 1,000행·유사어 160행을 CUDA로 생성했습니다. 작업 시간 630.78초에는 새 CUDA 환경 설치, 자료 검증과 특징 생성이 포함됐습니다. 최대 Job 커밋은 2.85GiB였습니다. 완료 영수증을 확인한 뒤 Chrome에서 모델 3개에 대해 각각 10,000회 학습을 시작했습니다. 근거는 제한 검증 프로젝트의 `workflow.json`, `replay-resources`와 작업 `d6f0e1f559a84aaba83a3b90628e7f72`의 완료 기록입니다.
- 특징 검사 개선 소스의 관련 Python 검사 95개가 통과했습니다. wheel과 sdist를 빌드했고 격리 설치의 `sample` 명령과 수정 모듈 7개의 해시를 확인했습니다. 고자원 Chrome 프로젝트에는 이 소스를 적용한 뒤 설정·검수 입력·이력과 이전 영수증 11개가 보존됨을 확인했습니다. 근거는 `feature-audit-targeted-pytest.xml`, `feature-audit-release-evidence.json`, `formal-feature-audit-high-rollout-preservation.json`입니다.
- 제한 Chrome에서 CUDA 모델 3개가 각각 10,000회 학습을 완료했고 세 ONNX 및 묶음 manifest의 해시를 대조했습니다. 보조 자료 세 풀을 먼저 GPU에 올렸고 Windows 호스트 커밋 여유에 따라 일반 비호출 1,567,930행을 검증 중에 GPU로 옮겼습니다. 나머지 행은 저장 순서로 읽은 뒤 샘플 순서를 복원했습니다. 학습 전체는 487.20초, 최대 Job 커밋 7.91GiB와 PyTorch 예약 4.66GiB였습니다. Chrome에서 공통 평가 자료 준비와 평가를 시작했습니다. 근거는 `formal-limited-training-completed-audit.json`입니다.
- 제한 Chrome 실행의 48,137개 CUDA 평가와 결과 내보내기가 끝났습니다. 모델 묶음·점수 파일·작업 영수증 27개 및 실제 채점한 전체 입력 목록의 SHA-256을 대조했습니다. 평가 준비 결과에는 호출어만 담은 목록의 해시가 전체 목록 경로 옆에 남아 있음을 재현했습니다. 새 결과에는 두 목록의 경로·해시를 분리해 기록하고, 이미 완료된 실행은 두 실제 파일을 각각 확인합니다. 근거는 `formal-limited-web-completed-audit.json`입니다.
- 수정 전 평가 준비의 해시 불일치를 회귀 검사로 재현했고, 수정 후 새 목록과 기존 목록을 재사용하는 분기 모두 통과했습니다. 관련 검사 17개와 Studio 계산 계약 21개를 확인했습니다. 제한 실행의 CUDA 채점·점수 저장은 1,047.20초였으며 완료한 작업자 중 상한을 넘긴 사례는 없었습니다. Chrome의 평가 완료 48,137개 표시와 학습 결과 표를 확인한 뒤 고자원 Chrome에서 26GiB Job·20GiB PyTorch 조건의 호출어 본생성을 시작했습니다. 근거는 `development-manifest-{before,after}-pytest.xml`, `development-manifest-contract-parity.json`, `formal-limited-web-completed-audit.json`입니다.
- 특징 검증 개선을 포함한 전체 Python 회귀 검사에서 2,846개가 통과하고 10개를 생략했습니다. 별도 CUDA 검증 대상 4개는 앞선 소스의 격리 실행에서 각각 통과했습니다. 나머지는 Windows 심볼릭 링크 권한이나 선택적인 원본 음원 자료가 필요합니다. 전체 회귀 실행의 마지막 약 10분은 고자원 호출어 생성과 겹쳤습니다. 저장한 평가 준비 수정 소스에서 wheel·sdist를 빌드하고 격리 설치의 `sample` 명령과 모듈 해시를 확인했습니다. 근거는 `feature-audit-full-pytest.xml`, `graph-lifecycle-cuda-{regression,evaluation-test}.xml`, `development-manifest-release-evidence.json`입니다.
- 고자원 Chrome의 학습용 1,000개와 공통 평가용 2,000개 생성 작업은 1,863.25초에 완료됐습니다. 두 묶음의 후보 WAV 3,011개와 저널·영수증의 해시를 검증했고, 기술 검사에 통과한 음원 해시는 묶음 사이에서 겹치지 않았습니다. 네 음원을 묶는 CUDA 그래프가 기준 목소리 50개에서 검증을 통과했습니다. 최대 Job 커밋은 20.65GiB, PyTorch 예약은 9.52GiB였습니다. 생성 도중 제한 환경의 WAV 재확인을 중단하고 완료된 검증 서버를 종료해 호스트 커밋 약 1.09GiB를 확보했습니다. 이 재실행에는 앞선 전체 테스트와 읽기 작업이 겹친 구간이 포함됩니다. 근거는 `formal-high-web-positives-integrity.json`, `formal-low-idle-server-released.json`입니다.
- 고자원 프로젝트에서 본생성 저장 경계에 평가 자료 목록 해시 수정을 적용했습니다. Chrome에 1,000·2,000개 완료가 그대로 표시됐고, 이전 설정·검수·결과와 영수증 12개를 대조했습니다. 이후 대표 음원 50개의 자동 재생을 시작했습니다. 근거는 `formal-development-manifest-high-rollout-preservation.json`입니다.
- 고자원 Chrome에서 호출어 대표 50개와 유사어 대표 8개를 음소거 상태로 실제 재생해 기본 판정을 저장했습니다. 제한 환경과 같은 유사어 8종을 네 목소리씩 묶어 CUDA로 합성해 160회 시도에서 160개가 파일 검사를 통과했습니다. 합성은 263.44초였고 최대 Job 커밋과 PyTorch 예약은 13.90·5.87GiB였습니다. 근거는 고자원 프로젝트의 `review`, `runtime/tts_execution.json`과 `replay-resources`입니다.
- 고자원 환경의 특징 추출은 기존 일반 비호출 5,625,000행의 해시를 검증하고 한국어 비호출 1,981행·호출어 1,000행·유사어 160행을 CUDA에서 추출했습니다. 공용 CUDA 실행 환경의 기존 영수증 해시가 같았고 작업은 306.78초, 최대 Job 커밋은 2.85GiB였습니다. Chrome에서 모든 행의 완료 표시를 확인하고 학습을 시작했습니다. 근거는 고자원 `features` 단계 영수증 및 `replay-resources`와 `formal-shared-runtime-install.json`입니다.
- 고자원 환경의 CUDA 학습 작업은 338.13초에 모델 3개를 각각 10,000회 갱신했습니다. 보조 자료 세 풀을 GPU에 먼저 적재한 뒤 실제 호스트 커밋 여유에 맞춰 일반 비호출 4,911,937행을 검증과 함께 GPU에 적재했습니다. 나머지 행은 저장 순서로 읽어 샘플 순서를 복원했고 세 모델이 한 번 만든 입력 캐시를 공유했습니다. 최대 Job 커밋·PyTorch 예약은 17.53·14.27GiB였습니다. Chrome의 세 모델 완료 표시를 확인하고 성능 평가를 시작했습니다. 근거는 고자원 `training` 단계 영수증 및 `replay-resources`입니다.
- 고자원 평가 준비의 영수증에서 호출어 48,000건 목록과 비호출 녹음 137개를 합친 전체 목록의 경로와 해시를 각각 검증했습니다. 실제 평가가 전체 목록의 SHA-256을 기록했고 CUDA에서 48,137건을 채점했습니다. 결과 내보내기 뒤 모델 묶음·점수 파일·완료 이력 영수증 26개를 대조했습니다. Chrome에 48,137건 완료와 모델 3개·앙상블 결과 표가 표시됐습니다. 근거는 `formal-high-development-manifests-audit.json`, `formal-high-web-completed-audit.json`입니다.

### 이전 소스의 운영 규모 완료 실행 비교

단계 시간은 저장된 영수증의 시도별 시작·완료 차이를 합산합니다. 처음부터 완료까지의 시간에는 검수·일시정지·재시도 대기도 들어갑니다. 평가 채점·캐시 저장 시간은 내부 실행 기록에서 가져옵니다.

| 구분 | 보관 기준선 | 자원 제한 재실행 | 고자원 재실행 |
| --- | ---: | ---: | ---: |
| 시작부터 완료까지 | 14시간 54분 24초 | 6시간 39분 56초 | 8시간 24분 43초 |
| 단계 실행 합계 | 6시간 42분 44초 | 3시간 53분 27초 | 2시간 26분 48초 |
| 자료 준비 | 10,490.84초 | 3,667.68초 | 3,044.09초 |
| 호출어 본생성 | 2,570.85초 | 5,119.04초 | 1,865.65초 |
| 특징 추출 | 490.26초 | 639.25초 | 310.24초 |
| 학습 | 581.43초 | 488.76초 | 343.18초 |
| 평가 준비 | 809.52초 | 335.28초 | 281.09초 |
| 성능 평가 | 3,504.41초 | 1,612.72초 | 1,290.74초 |
| 채점과 캐시 저장 | 기록 없음 | 1,047.20초 | 784.09초 |
| 최대 Job 커밋 | 기록 없음 | 15.41GiB / 상한 16GiB | 20.65GiB / 상한 26GiB |
| 최대 PyTorch 예약 | 기록 없음 | 7.71GiB / 상한 8GiB | 14.27GiB / 상한 20GiB |
| GPU 전체 VRAM 관측 최대 | 기록 없음 | 12.79GiB | 16.48GiB |

- 같은 RTX 4090에 작업자 커밋과 PyTorch 할당 상한을 각각 적용했습니다. 두 실행의 성공한 작업자는 각 상한을 지켰습니다. GPU 전체 VRAM에는 화면 표시와 다른 프로세스 사용량도 포함됩니다. 물리적으로 VRAM이 더 작은 다른 GPU의 검증은 남아 있습니다. 해당 장치에서는 `tts_runtime.py`의 합성 그래프 자격 확인과 `train.py`의 캐시 선택부터 소규모 실제 CUDA 입력으로 검증할 수 있습니다.
- 고자원 단계 실행 합계는 보관 기준선보다 약 63.5% 짧았습니다. 보관 실행과 재실행은 다운로드·캐시 조건이 다르고 새 기준 목소리에서 생성한 평가 음원이 다릅니다. 단계별 처리 변경의 효과는 동일 입력 표본을 교차 실행한 기록에서 확인할 수 있습니다. 전체 공통 평가 음원 30시간의 재정규화·재사용 시간은 동일 조건으로 재측정하지 않았습니다. 이 구간을 비교할 때는 `evaluation_materials.py`가 선택한 같은 구간 목록과 HDD 캐시 상태를 고정해야 합니다.
- 개발 평가의 모델별 오탐·미탐과 전체 단계 시간·커밋·VRAM 수치는 `formal-web-workflow-comparison.json`에 저장했습니다. 두 재실행의 원시 집계는 임계값 0.5와 연속 1프레임 조건입니다. 고정 입력에서 점수를 비교한 평가 대안의 결과는 `formal-evaluation-pcm-comparison.json`과 `formal-evaluation-head-small-comparison.json`에 있습니다. 모델 채택 여부는 절차 검증에서 평가하지 않았습니다.
- 최종 코드의 전체 Python 회귀 검사는 25분 9.54초에 2,846개 통과·10개 생략으로 끝났습니다. Node 화면 계약 10개도 통과했습니다. 전체 검사에서 생략한 CUDA 4개는 실제 장치에서 별도로 통과했습니다. 나머지 6개에는 Windows 심볼릭 링크 권한 또는 특정 원본 음원 표본이 필요합니다. 근거는 `development-manifest-full-pytest.xml`, `development-manifest-browser-contracts/summary.json`입니다.
- 평가 목록 수정 소스에서 CUDA 입력 공급 검사 3개와 실제 평가 WAV 1개의 배치·스트리밍 동일성 검사를 통과했습니다. 같은 동봉 WAV에 대해 소스 CLI, 격리 설치한 wheel의 CLI와 `WakeWordDetector.predict_file`이 동일한 감지 결과를 반환했습니다. 근거는 `development-manifest-cuda-{training,evaluation}.xml`, `development-manifest-inference-parity.json`입니다.
- 최종 문서가 포함된 배포 파일의 크기·해시와 설치 결과는 `adaptive-final-release-evidence.json`에 기록합니다.

## PC 웹 화면 정리

| 순서 | 범위 | 확인할 내용 | 상태 |
| --- | --- | --- | --- |
| 1 | 수정 전 기준선 | Studio·듣기·결과·마이크 진입점, Node 계약, Chrome 창 너비, Python 및 배포 빌드 | Python 2,825개 통과·7개 생략, Node 10개 통과, Chrome 88개 관측, wheel·sdist 생성 |
| 2 | PC 접속 안내 | 1024 CSS px 이하에서 안내만 표시하고, 같은 출처에 삽입된 화면은 바깥쪽 창을 기준으로 판단 | Chrome에서 경계 너비, 초기 로딩, 창 크기 전환 확인 |
| 3 | 공통 화면 | Studio 단계, 검수·미리 듣기, 결과·마이크의 공통 배치와 PC 창 반응형 확인 | Node 계약 10개, 관련 Python 165개 통과 |
| 4 | 최종 검사 | 화면별 로그와 데이터 대조, 새 내보내기 및 배포 자원 확인 | Chrome 116개 관측 및 Studio 19단계 확인. 전체 Python 2,824개 통과·1개 실패·7개 생략. 실패한 모듈 재실행 32개 통과 |

검사 파일은 `storage/checks/20261130-151941-415-desktop-web/`에 저장합니다. 수정 전 웹 진입점과 너비별 결과는 `baseline-chrome.json`, Node 계약은 `baseline-contracts/summary.json`, 빌드는 `baseline-build.log`에 있습니다. 기준선에서는 390·768·1024px에서도 화면이 열렸으며, 좁은 결과 페이지는 표 대신 별도 지표 목록을 사용했습니다. 기존 완료 실행과 결과 내보내기는 읽기 전용으로 다룹니다.

- 실제 Chrome과 로컬 서버에서 12개 페이지와 8개 삽입 화면을 확인했습니다. 독립 화면은 390·768·1023·1024·1025·1280·1440·1920 CSS px와 높이 540px인 PC 창을 검사했습니다. 너비를 되돌렸을 때 준비 자료 화면으로 복귀했습니다. Studio의 초기 로딩 스타일이 접속 안내까지 숨기는 문제를 수정해 다시 검사했습니다. 근거는 `baseline-live-chrome.json`, `final-live-chrome.json`입니다.
- 검수 판정 저장, 결과 표와 음원별 모델 반응, 가상 마이크 PCM 입력과 정지 동작을 전후 대조했습니다. 1025×540 창 안의 마이크 화면에서 감지 방식 이름의 불필요한 줄바꿈을 수정했습니다. 동봉 예제와 직접 내보낸 결과는 브라우저에서 로컬 파일로도 열었습니다. Studio의 연산 계약 해시와 동봉 모델 파일이 일치했습니다. 근거는 `verified-delivery-final.log`, `execution-contract.log`, `final-devices-chrome.json`입니다.
- 새 wheel과 sdist에서 공통 자원과 템플릿의 바이트를 대조했고, 격리 설치한 wheel에서 `korean_openwakeword sample`을 실행했습니다. 물리 마이크는 연결하지 않았습니다.
- 초기 설정 4단계와 저장 상태를 넣은 나머지 15단계를 Chrome에서 열었습니다. 이 가운데 진행·검수·결과·마이크 단계는 1025×540부터 1920×1080까지 및 1024px에서 확인했습니다. 전후 비교는 `baseline-chapters-chrome.json`, `final-chapters-chrome.json`에 있습니다.
- 기존 작업의 호환 업데이트는 직전 소스로 만든 일시정지 표본에서 검증했습니다. 변경 후 서버에서 업데이트를 적용해 설정 파일 해시·검수 입력·완료 이력이 같은지 확인했습니다. 근거는 `verify-resume.log`입니다.
- 전체 Python 실행 중 `tests/test_korean_library_common_io.py`의 `test_concurrent_windows_json_readers_only_observe_complete_publications`에서 Windows 파일 읽기 권한 오류가 한 번 발생했습니다. 관련 `common.py`의 전후 해시는 일치했습니다. 같은 사례를 단독으로 네 번 실행해 통과했고, 전체 실행 종료 뒤 해당 모듈의 32개 검사도 통과했습니다. 재발하면 Windows가 반환한 읽기 오류와 파일 교체 재시도 기록을 확인합니다. 전체 실행은 `baseline-pytest.xml`, `final-pytest.xml`, 재검사는 `io-module-recheck.log`에 있습니다. 생략 7개는 실제 참조 음원 표본, 별도 CUDA 검증, Windows 심볼릭 링크 권한이 필요한 기존 검사입니다.

## 작업 자료 정리

- 기준선은 라이브러리 Python 2,825개 통과·7개 생략, 웹 계약 10개 통과였습니다. 공유 경로의 참조를 확인한 뒤 전용 자료와 임시 검사 출력을 정리했습니다.
- 공개 CLI·저장소·배포 검사 64개와 웹 계약 10개가 통과했습니다. 동봉 모델을 검증했고, 라이브러리 파일 157개의 SHA-256이 직전 배포 검증본과 일치했습니다. 새 wheel과 소스 패키지에 대한 내용 검사도 통과했습니다. 기록은 `storage/checks/20261130-data-cleanup/`에 있습니다.

## 작업 순서

| 순서 | 범위 | 확인할 내용 | 상태 |
| --- | --- | --- | --- |
| 1 | 수정 전 기준선 | 전체 Python 테스트, Node 화면 계약, wheel·sdist 빌드, 동봉 모델의 CLI 추론 | 완료 |
| 2 | 웹·작업 관리 | 현재 목록·이동·진행 계약에 맞춰 화면 검사를 고칩니다. | Node 10개 통과 |
| 3 | 자료·캐시·음성 생성 | 캐시 연결 검증, 환경 복원, 기존 자료와 연결된 호환 규칙, Studio 용량 표시를 확인합니다. | 저장 기능 및 자료 호환 검사 완료 |
| 4 | 학습·런타임·평가 | 추론 API와 기존 번들, GPU 채점과 Final 잠금을 확인합니다. | 기능별 검사 및 실제 CUDA 시험 통과 |
| 5 | 설치·배포·문서 | README, AGENTS, FEATURES와 이 기록을 검증한 명령 및 배포 범위에 맞춥니다. | 파일 링크와 배포 포함 여부 확인 |
| 6 | 최종 확인 | 기능별 검사를 합쳐 다시 실행하고 소스 패키지와 별도 설치 wheel에서 주요 API를 확인합니다. | 완료 |

## 환경과 재개

- 검사 산출물과 임시 파일은 선택한 작업 드라이브의 `storage/refactor-20261130/`에 둡니다. 사전 확인 시 여유 공간은 약 1.21TB였습니다. 이전 배포의 wheel과 sdist는 합계 약 58MB입니다. 검사마다 서로 다른 임시 경로를 사용하며 신규 대용량 학습 자료 다운로드는 이 작업에 포함하지 않습니다.
- Python 3.12.7과 Node 24.14.0을 사용합니다. 확인한 장치는 논리 프로세서 16개와 RTX 4090 24GiB입니다. 이 범위는 Python 테스트·작은 모델·압축 빌드의 CPU 및 디스크 작업이 중심입니다. 대량 생성·자료 전송이나 실제 학습·Final 평가의 처리량으로 해석할 수 없습니다.
- 로그와 JUnit 결과로 실패 ID를 확인한 뒤 해당 기능의 테스트부터 다시 실행합니다. 작업 폴더에 Git 메타데이터가 없어 소스 비교에는 수정 전 사본을 사용합니다. 전체 기준선과 격리 빌드는 같은 수정 전 소스의 배포 허용본에서 재실행했습니다. 두 전체 검사 실행이 같은 디스크에 중복 작업을 쓰지 않도록 초기 라이브 체크아웃의 실행은 종료했습니다.

## 수정 전 결과

| 검사 | 상태 | 근거 |
| --- | --- | --- |
| Python `tests` 전체 | 수정 전 사본 2,820개에서 2,737개 통과, 76개 실패, 7개 생략 | `baseline-all.log`, `baseline-all.xml` |
| Node 화면 계약 | 7개 통과, 3개 실패 | `baseline-browser/summary.json`. 음원 목록 문구, 다운로드 진행 표현, Studio 목록 요소에서 실패 |
| wheel과 sdist | 수정 전 배포 사본에서 둘 다 생성 | `baseline-local-build.log`, `baseline-release-source.json` |
| CLI·동봉 번들 | 도움말과 번들 검증 통과. 기본 캐시 연결이 끊겨 기본 데모는 시작 실패. 별도 캐시에서 소스 데모로 20세션 채점 및 사이트 생성 통과 | `baseline-cli.log`, `baseline-sample.json`, `baseline-demo.log`, `baseline-source-demo.log` |

## 문서와 코드 대조

| 기존 설명 또는 가정 | 실제 동작과 근거 |
| --- | --- |
| 준비 자료에서 긴 목록을 페이지로 나눈다 | `studio_story.js`의 `renderMaterials`가 학습용과 평가용 전체 행을 두 열에 렌더링합니다. 짧은 PC 창에서는 본문을 스크롤합니다. |
| 다운로드는 최대 3개에서 시작해 10% 개선을 요구한다 | `plan.md`의 초기 설명과 달리 `downloads._DownloadAdmission`은 출처마다 하나에서 시작합니다. 여러 관측 구간의 처리량이 변동 폭보다 높을 때 슬롯을 늘립니다. 수동 모드와 전체 상한은 유지합니다. |
| 일시정지는 항상 단계가 끝날 때 적용된다 | `studio_jobs.request_stage_pause`와 `studio_worker._run_pausable_stage`가 생성·특징 추출·학습·평가에 체크포인트 중단을 제공합니다. |
| CUDA 평가에서 임계값 근처를 CPU로 다시 계산한다 | 현재 채점 계약은 `evaluation_backend.CUDA_SCORING_PROTOCOL`의 `cuda_batch_fp32_device_v1`입니다. `evaluate.evaluate`는 CPU 접두 점수를 이 경로에 섞는 새 평가를 거부합니다. 이전 기록의 검증 함수와 시험은 유지합니다. |
| 현재 웹의 결과 사이트가 공통·Final WAV 사본을 만든다 | `site.export_site`는 Studio에서 `studio_reference_v1`을 사용합니다. Studio의 결과 WAV 사본 계산은 0B입니다. 독립 사이트의 복사 시나리오는 기존 예산 함수 기본값으로 남아 있습니다. |
| 짧은 호출어 합성의 현재 상한은 102토큰이다 | `tts._short_clone_token_limit`은 8초·100코덱 프레임에 EOS 1개를 추가합니다. 이미 발행한 말미 복구 계획만 추가 토큰을 사용합니다. |

## 수정 후 기능별 확인

| 기능 | 변경과 검증 | 근거 |
| --- | --- | --- |
| 웹 화면 | 세 실패의 원인이었던 이전 문구·화면 배치·진행률 기대값을 갱신했습니다. 폴더형 음원 목록, 자동 재생 방지, 파일 전송과 추출 진척, 재사용 자료 표시를 검증했습니다. 화면 계약 10개가 모두 통과했습니다. | `final-browser/summary.json` |
| 저장 위치·자료 준비 | 디렉터리의 실제 대상을 확인한 다음 임시 폴더와 환경을 설정합니다. 처음 불러온 Hugging Face 상수도 작업 전 값으로 복원합니다. 저장 테스트 14개와 최초 설치·재시도·재사용을 포함한 Windows 실행기 테스트 5개가 통과했습니다. 자료 검사 34개에서 `.part` 이어받기, 기존 WAV·FLAC의 PCM·특징·ONNX 해시, 이전 완료 기록 재사용을 확인했습니다. | `materials-test/storage.xml`, `launcher-final/launcher.log`, `materials-test/compat.xml` |
| Studio 시작과 기존 작업 | 저장한 두 구현 해시가 과거 검수 계약을 만들 수 있을 때만 이전 계약을 계산합니다. 보호 대상 파일과 21개 단계의 동일한 계산 계약을 수정 전후 비교했습니다. | `phase-contract-pytest.log`, `final-contract-and-docs.log` |
| 챕터 이동·사전 검수 | 챕터의 **다음**과 실제 작업 **시작**을 별도로 호출하도록 테스트를 고쳤습니다. 현재 챕터와 맞지 않는 시작, 중복 이동, 중단 복구 및 기존 완료 기록을 확인해 21개가 통과했습니다. 파일럿 검사의 모의 작업은 현재 `pause_requested` 콜백 전달을 확인하며 관련 28개가 통과했습니다. | `navigation-red.log`, `navigation-green.log`, `pilot-final/red.log`, `pilot-final/green.log` |
| 과거 이관과 장치 설정 | 과거 실행 계약의 해시를 보존한 영수증과 대조한 뒤 테스트에 사용했습니다. 이관 허용 범위를 그대로 두고 저장된 장치 설정과 일시정지 콜백을 함께 검증해 16개가 통과했습니다. | `refactor-migration-target.log`, `studio-legacy-green.log` |
| 단계별 처리 | 모의 작업에서 실행 옵션과 레시피 입력의 경계를 맞췄습니다. 일시정지 전달, 학습 재개와 이전 배경음 정책 검사를 포함해 71개가 통과했습니다. 실제 소규모 특징 추출·학습·번들 내보내기·CPU 평가·결과 사이트가 이 검사에 포함됩니다. | `studio-steps-red.log`, `studio-steps-green.log` |
| 결과 사이트·용량 | Studio 용량 표의 WAV 사본을 0B로 계산합니다. 독립 사이트 복사 예산은 유지합니다. 특징 작업의 테스트 대역이 `pause_requested`를 누락해 실패하던 경우를 고쳤고, 결과 참조 범위 재검사 4개가 통과했습니다. | `baseline-budget.log`, `phase-budget.log`, `baseline-context.log`, `final-context.log` |
| 학습·CLI | 세 판별기의 실제 소규모 CPU 학습, 중단 체크포인트에서 재개한 모델·ONNX 해시, CLI와 설치 점검 명령을 포함한 45개가 통과했습니다. | `final-training-cli.log` |
| CUDA 평가 | WAV 전체 길이로 호출 구간을 확인한 뒤 완전한 80ms 프레임으로 채점합니다. 평가 회귀 104개와 감지 설정 추천·장치별 평가 재개 등을 포함한 통합 검사 102개가 통과했습니다. 실제 RTX 4090 시험에서 배치와 스트리밍 점수가 일치했고, 양성·음성 WAV 두 개의 172프레임 평가와 완료 기록도 실제 CUDA로 확인했습니다. | `gpu-tail-red.log`, `gpu-final.log`, `compute-integration-final.log`, `gpu-real.log`, `cuda-evaluation-smoke.log` |
| Final 잠금 | 검증한 프로젝트·번들·개발 보고서와 완료 기록의 해시를 쓰기 직전에 다시 봅니다. 같은 위치를 동시에 잠글 때 먼저 작성한 파일을 보존합니다. 변경한 입력을 거부하는 경우를 포함해 관련 35개가 통과했습니다. | `freeze-race-before.log`, `freeze-after.log` |
| 별도 설치 wheel | 설치한 패키지 파일 157개가 현재 소스와 일치합니다. 동봉 파일 33개 해시, WAV 추론 이벤트 1건, CPU 개발 평가 20세션과 수정 전 결과 지표 일치, 로컬 Studio `/api/recipes`와 마이크 `/api/info`를 확인했습니다. 소스 압축에 README·FEATURES·PLANS가 포함됐습니다. | `final-build.log`, `final-install-smoke.log`, `final-wheel-package-sha256.log` |
| 보존된 이전 실험 | 2026-10-09에 저장한 앙상블의 manifest와 모델 3개, 전처리 모델 3개의 SHA-256이 영수증과 일치합니다. 이 실험 형식은 현재 휴대용 CLI에서 수정 전후 동일한 형식 오류를 반환합니다. | `archived-ensemble-integrity.log` |

계산 입력과 저장 형식이 같은 수정에만 파일 전체 해시를 지정해 호환 처리했습니다. 과거 `automatic_v1/v2`의 자료·검수 계약, 한 멤버 평균 번들, 기존 GPU/CPU 평가 증명의 검증 함수는 사용처와 회귀 시험을 확인해 보존했습니다.

## 최종 Python 결과

- 전체 실행은 2,832개 중 2,785개를 통과했습니다. 수집 뒤 고친 챕터 이동, 파일럿, 단계 처리, Studio 이관·장치 설정 테스트의 최초 실패 40개는 각각 같은 테스트 ID로 재검사해 모두 통과했습니다. 전체와 재검사 기록을 대조한 결과는 **2,825개 통과, 7개 생략**입니다.
- 생략은 Windows 링크 권한 5개, 선택 실물 음성 fixture 미제공 1개, 선택 CUDA 검증 1개입니다. CUDA 검증은 같은 함수를 별도로 실행해 통과했습니다.
- 원본 결과는 `final-suite.xml`, 보완한 기록은 `navigation-green.xml`, `pilot-final/green.xml`, `studio-steps-green.xml`, `studio-legacy-green.xml`, ID별 대조 결과는 `suite-summary.log`에 있습니다.

## 남은 문제와 확인 범위

1. `scripts/Use-ProjectStorage.ps1`의 기본 캐시에 있는 `storage/runtime_cache/huggingface/hub` 연결은 대상에 접근할 수 없습니다. 연결을 보존한 상태에서 작업 드라이브의 유효한 `-CacheRoot`로 새 웹 실행, wheel 설치와 평가를 확인했습니다. 원래 경로를 복구할 때는 대상과 참조 파일의 해시를 확인합니다.
2. 새 운영 규모의 공개 자료 다운로드·대량 TTS·48,000회 공통 평가와 독립 Final 전 과정은 전용 원본, 장치 시간과 작업 공간이 필요합니다. 이번에 확인한 범위는 새 소규모 CPU 학습, 샘플 추론, 제한된 실제 CUDA 평가와 기존 Final 잠금·출처 검사입니다. 마이크는 HTTP 및 PCM 프레임 처리로 확인했습니다. 물리 장치의 권한과 음향 입력은 별도 시험이 필요합니다.
3. `runtime.py`의 실행 번들은 정해진 schema와 감지 기준을 요구합니다. 보존한 실험 전용 앙상블을 현재 CLI로 실행하려면 원래 감지 규칙의 동등성을 먼저 대조하고, 별도 위치에 휴대용 묶음을 만들어 검증해야 합니다.
4. `korean_openwakeword/runtime.py`, `evaluation_workers.py`, `tune.py`, `calibration.py`에는 프레임 시간과 감지 구간을 계산하는 코드가 각각 있습니다. 공통화에 앞서 실시간 처리, 벡터화 추천 및 기존 저장 점수의 동일성을 수치로 확인할 시험이 필요합니다.
