#!/bin/zsh
# Top-20 maps of houseexpo_all_maps/symmetric_rooms_ranking.csv, best vs random,
# candidate-A defaults, same settings as run_validation.sh (30 repeats, 200 steps).
cd "$(dirname "$0")/../.." || exit 1
export OUT=validation/symmetric_top20
export D=resources/maps/2d/houseexpo_all_maps
export SEED=${SEED:-1}
export REPEATS=${REPEATS:-30}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
# macOS xargs -I caps the command at 255 bytes, so pass the map name as $1 instead.
xargs -P ${JOBS:-9} -n 1 zsh -c '
  python tests/experiment_movement.py --maps $D/$1/$1.yaml --images $D/$1/$1_c.png \
    --seed $SEED --repeats $REPEATS --max-steps 200 --out $OUT/$1_seed$SEED.csv \
    > $OUT/$1_seed$SEED.txt 2>&1 && echo "done $1" || echo "FAILED $1"' _ < $OUT/maps.txt
echo "all finished"
