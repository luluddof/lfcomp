while [ ! -f e.log ]; do sleep 3; done
../../.venv/Scripts/python j_chroma.py > j.log 2>&1
