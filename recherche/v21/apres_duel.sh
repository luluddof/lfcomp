P=.venv/Scripts/python; D=data/runs/v21
until grep -q "^fin 3000" $D/duel4.log || grep -q Traceback $D/duel4.log; do sleep 5; done; sleep 5
$P -m lfcomp.refine_stream --init data/runs/m4.ck2 --out $D/soap4 --steps 4000 --opt soap --batch 4 --pool 16 --visits 80 --skip 12 --lr 4e-4 >> $D/duel4.log 2>&1
$P recherche/v21/juge2.py 300 v2=data/runs/m4.ck2 adam4=$D/adam4.ck large4=$D/large4.ck soap4=$D/soap4.ck
