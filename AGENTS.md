# 저장소 작업 규칙

- 코드·자료 변경 전에 사용처와 현재 결과를 확인하고 [PLANS](PLANS.md)에 기준선과 검증 순서를 기록합니다.
- 검증용 프로젝트와 결과는 새 `storage/checks/` 하위 폴더에 둡니다. Python이나 pip를 실행하기 전에 `scripts/Use-ProjectStorage.ps1`을 적용합니다. 실제 학습이나 대용량 다운로드 전에 저장 위치와 필요 용량을 확인합니다.
- 저장된 프로젝트는 설정과 단계별 계산 계약, 입력과 완료 기록의 해시를 확인합니다. 기존 프로젝트는 읽기 검증으로 확인하고 생성·변경 검사는 새 폴더에서 실행합니다.
- 사용자 자료나 완료 기록을 지우려면 경로와 영향을 확인하고 승인을 받습니다. 파일을 이동할 때는 원본을 보존하고 사본의 SHA-256과 참조를 확인한 뒤 경로를 전환합니다.
- 공개 CLI 또는 Python API를 변경하면 소스 실행과 wheel 설치에서 각각 검사합니다. 배포 대상은 `MANIFEST.in`과 `scripts/package_library.py`에서 확인합니다.
- 기능별 검사 후에는 Python 전체 검사, Node.js 화면 계약, wheel·sdist 빌드와 동봉 모델 검증을 다시 실행합니다. 명령과 필요한 의존성은 [테스트와 빌드](README.md#테스트와-빌드)에 있습니다.

## 검증 명령

저장소 루트에서 검증용 가상환경을 활성화하고 README의 테스트 의존성을 설치한 뒤 실행합니다.

```powershell
$checkDir = Join-Path $PWD ('storage/checks/' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
. .\scripts\Use-ProjectStorage.ps1 -CacheRoot (Join-Path $checkDir 'cache')
python -m pytest tests -q -ra --basetemp (Join-Path $checkDir 'pytest') --junitxml (Join-Path $checkDir 'pytest.xml')
python scripts/check_browser.py --output (Join-Path $checkDir 'browser')
python -m build --outdir (Join-Path $checkDir 'dist')
python -m korean_openwakeword sample
```
