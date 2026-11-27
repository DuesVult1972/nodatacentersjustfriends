@echo off
echo No Data Centers, Just Friends: downloading the crew models from Hugging Face.
echo This can take a while (the big one is about 16 GB). You can close it and run it again later: it picks up where it stopped.
powershell -NoProfile -ExecutionPolicy Bypass -Command "iwr -UseBasicParsing https://ndcjf-meet.ndcjf-meet.workers.dev/install/get-models.ps1 | iex"
pause
