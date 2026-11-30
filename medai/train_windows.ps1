Set-Location $PSScriptRoot
& .\.venv\Scripts\Activate.ps1
python -m ml.train            # diabetes, heart, kidney (EDA + models + reports)
python -m ml.train_images     # only if data\images\<condition>\<class>\ folders exist
