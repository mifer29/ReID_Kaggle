4) Train the model
In order to train the model first make sure that all the configuration settings and paths are correct. Then run the following line:

python train.py --config_file "config/UrbanElementsReID_train.yml"
5) Inference (Result Track Submission Generation)
To generate the final ranking for the competition, use the update.py script. This will process the test images and create a track_submission.csv file containing the top 100 candidates for each query. This file is what you typically upload to Kaggle or use for final scoring.

python update.py --config_file "config/UrbanElementsReID_test.yml" --track "path to store the files/track"
6) Local Evaluation (mAP & CMC Metrics)
If you want to calculate the performance of your model locally (without uploading to Kaggle) in the UAM dataset external data, use the evaluation script. This script compares your generated track_submission.csv against the ground truth (query.csv and test.csv) to calculate Mean Average Precision (mAP) and Cumulative Match Characteristic (CMC) curves.

python evaluate_csv.py --path "path/to/dataset/csv_folder/" --track "path/to/track_submission.csv"




https://github.com/liyuke65535/Part-Aware-Transformer
https://github.com/vpulab/Urban-Elements-ReID---baseline/tree/main


Guide for the kaggle competition:
- git clone https://github.com/mifer29/ReID_Kaggle.git
- conda create -n pat python==3.10
- conda activate pat
- bash enviroments.sh
- weights: ViT-B
