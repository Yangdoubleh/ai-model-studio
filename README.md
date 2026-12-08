# AI Model Studio

PyTorch로 텐서, 행렬 연산, 자동 미분, 신경망의 활성화 함수를 실습하는 프로젝트입니다. 아래 명령은 Windows PowerShell 기준입니다.

## 1. 프로젝트 열기와 uv 설치

Git, Visual Studio Code, Windows 패키지 관리자 `winget`이 설치되어 있어야 합니다. 저장소를 처음 받는 경우 아래 명령을 실행합니다. 이미 내려받았다면 `pyproject.toml`과 `uv.lock`이 있는 폴더에서 진행합니다.

```powershell
git clone https://github.com/Yangdoubleh/ai-model-studio.git
cd ai-model-studio
```

uv가 없다면 설치한 뒤 새 PowerShell 창에서 버전을 확인합니다. VS Code 통합 터미널에서 `uv`를 찾지 못하면 VS Code도 다시 열어 주세요. [uv 공식 설치 가이드](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
winget install --id astral-sh.uv -e
```

```powershell
uv --version
```

## 2. Python 3.12.16과 의존성 설치

프로젝트 루트에서 다음 명령을 실행합니다. 저장소의 `.python-version`은 `3.12`이므로, 현재 사용 중인 패치 버전까지 맞추려면 `3.12.16`을 명시합니다.

```powershell
uv python install 3.12.16
uv sync --locked --python 3.12.16
uv run --locked python --version
```

`uv sync`는 프로젝트 루트에 `.venv`를 만들고 `uv.lock`에 기록된 패키지와 기본 개발 의존성을 설치합니다. `--locked`는 잠금 파일을 갱신해야 하는 상태에서 오류를 반환합니다. 마지막 명령에서 `Python 3.12.16`이 출력되는지 확인합니다. [uv의 Python 버전 관리](https://docs.astral.sh/uv/guides/install-python/) · [uv의 의존성 동기화](https://docs.astral.sh/uv/concepts/projects/sync/)

## 3. 환경 확인과 실습 실행

```powershell
uv run --locked python scripts/check_environment.py
uv run --locked python experiments/fundamentals/01_tensor.py
```

환경 점검 스크립트의 마지막 줄에 `Environment check passed!`가 표시되면 PyTorch가 텐서 연산을 정상적으로 수행한 것입니다. 이 프로젝트는 CPU용 PyTorch를 사용하므로 `CUDA Available: False`와 `Selected Device: cpu`가 정상입니다.

기초 실습은 `experiments/fundamentals/`, 신경망 실습은 `experiments/02_neural_network/`에 있습니다. 실행할 파일의 상대 경로를 위 명령에 넣으면 됩니다.

## 4. VS Code에서 설정하고 실행하기

1. 프로젝트 루트에서 `code .`를 실행하거나 VS Code의 **파일 → 폴더 열기**로 프로젝트 루트를 엽니다.
2. **확장**에서 Microsoft의 **Python** 확장(`ms-python.python`)을 설치합니다. 중단점을 사용하려면 **Python Debugger** 확장(`ms-python.debugpy`)도 설치되어 있는지 확인합니다.
3. `Ctrl+Shift+P`로 명령 팔레트를 열고 **Python: Select Interpreter**를 실행합니다. 목록에서 프로젝트의 `.venv`를 선택합니다. 목록에 없으면 **Enter interpreter path**를 선택하고 프로젝트 폴더의 `.venv\Scripts\python.exe`를 지정합니다.
4. `scripts/check_environment.py`를 열고 편집기 오른쪽 위의 **Run Python File in Terminal**을 누릅니다. 터미널에서 Python 버전과 점검 결과를 확인합니다.
5. 디버깅하려면 실행할 파일에 중단점을 두고 `F5`를 누릅니다. 처음 실행할 때 디버거 구성을 묻는다면 **Python Debugger → Python File**을 선택합니다.

VS Code 통합 터미널에서도 3장의 `uv run` 명령을 그대로 사용할 수 있습니다. PowerShell이 가상 환경의 활성화 스크립트 실행을 차단해도 `uv run`으로 실행할 수 있습니다. [VS Code의 Python 시작 가이드](https://code.visualstudio.com/docs/python/python-quick-start) · [Python 인터프리터 선택](https://code.visualstudio.com/docs/python/environments)
