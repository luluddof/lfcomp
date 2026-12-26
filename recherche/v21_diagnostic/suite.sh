while ! grep -q "PAIRE v13 0.003" b_avif.log; do sleep 3; done
../../.venv/Scripts/python d_outils.py > d.log 2>&1
../../.venv/Scripts/python e_crops.py > e.log 2>&1
