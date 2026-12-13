#!/usr/bin/env bash
CMP=$HOME/el_final/compare
R=$(docker exec -u misys el_cmp bash /compare/run_one.sh frenet_s601526rec frenet-mlp - 5 601526 1 | tail -1)
echo "frenet_s601526rec|obs5|$R" | tee -a $CMP/results.txt
echo DONE4
