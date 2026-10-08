To get the project running from scratch after cloning, run these commands in your terminal:

Windows (PowerShell):

PowerShell
git clone <YOUR_REPO_URL>
cd MoveCheck-TUG
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
New-Item -ItemType Directory -Force models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" -OutFile "models/pose_landmarker_full.task"
python -m pytest -v
macOS / Linux:

Bash
git clone <YOUR_REPO_URL>
cd MoveCheck-TUG
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
mkdir -p models
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
python -m pytest -v
This sequence sets up an isolated Python 3.11 virtual environment, installs the required scientific and vision packages, downloads Google's official BlazePose .task model asset into models/, and runs the unit test suite to verify that everything works.