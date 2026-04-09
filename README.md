# Semantic Segmentation Project

## Models
- U-Net
- DeepLabV3+ (implemented using torchvision DeepLabV3 backbone)

## Prepare data
python3 prepare_camvid.py
## Dataset structure

data/camvid/
├── train/
│   ├── images/
│   └── masks/
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/


## Train
python train.py --model unet --data_dir ../data/camvid --epochs 40 --batch_size 8 --num_classes 12 --img_size 256
python train.py --model deeplabv3plus --data_dir ../data/camvid --epochs 40 --batch_size 8 --num_classes 12 --img_size 256
## Evaluate
python src/evaluate.py \
    --m1_type unet --m1_ckpt src/outputs/checkpoints/best_unet.pth \
    --m2_type deeplabv3plus --m2_ckpt src/outputs/checkpoints/best_deeplabv3plus.pth \
    --data_dir ./data/camvid \
    --num_classes 12 \
    --img_size 256 \
    --output_chart comparison_report.png




## Predict and save visualizations
python src/predict.py \
    --m1_type unet --m1_ckpt src/outputs/checkpoints/best_unet.pth \
    --m2_type deeplabv3plus --m2_ckpt src/outputs/checkpoints/best_deeplabv3plus.pth \
    --data_dir ./data/camvid \
    --num_classes 12 \
    --img_size 256 \
    --save_dir outputs/comparison_viz