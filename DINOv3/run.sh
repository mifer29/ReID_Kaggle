# Variant A (winner-style): random h-flip in training, flip-averaging TTA
python train.py --config_file "config/UrbanElementsReID_train.yml"
python update.py --config_file "config/UrbanElementsReID_test.yml" --track "results/dinov3_A/track"

# Variant B (direction-aware): h-flipped copies as new identities, query-only flip at inference
python train.py --config_file "config/UrbanElementsReID_train_dirAware.yml"
python update.py --config_file "config/UrbanElementsReID_test_dirAware.yml" --track "results/dinov3_B/track"

# Ensemble of both runs
python ensemble.py --runs results/dinov3_A/track results/dinov3_B/track --track results/ensemble/track
