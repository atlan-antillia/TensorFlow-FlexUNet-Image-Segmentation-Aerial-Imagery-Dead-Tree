<h2>TensorFlow-FlexUNet-Image-Segmentation-Aerial-Imagery-Dead-Tree (2025/12/31)</h2>
Toshiyuki Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for <b>Aerial Imagery-Dead-Tree</b> based on our <a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet</a> 
(TensorFlow Flexible UNet Image Segmentation Model for Multiclass) , 
and a 512x512 pixels Upscaled 
<a href="https://drive.google.com/file/d/16TascGIGMtqivQTVSu-gjjKW-jbmubzn/view?usp=sharing">
<b>Augmented-Dead-Tree-ImageMask-Dataset.zip</b></a> which was derived by us from <br><br>
<a href="https://www.kaggle.com/datasets/meteahishali/aerial-imagery-for-standing-dead-tree-segmentation/data">
<b>Aerial Imagery for Dead Tree Segmentation</b> </a> on kaggle.com.
<br><br>
<b>Data Augmentation Strategy</b><br>
To address the limited size of images and masks of the original <b>Dead-Tree</b> dataset, which contains 444 RGB images and masks  respectively,
we used our offline augmentation tool <a href="./generator/ImageMaskDatasetGenerator.py"> 
ImageMaskDatasetGenerator.py</a> to generate the Upscaled Augmented dataset. 
<br><br> 
<hr>
<b>Actual Image Segmentation for Dead-Tree Images of 512x512 pixels </b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the ground truth masks.
<br><br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet\Dead-Tree/mini_test/images/10045.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/masks/10045.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test_output/10045.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/images/10182.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/masks/10182.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test_output/10182.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/images/10405.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/masks/10405.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test_output/10405.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1  Dataset Citation</h3>
The dataset used here was derived from <br><br>
<a href="https://www.kaggle.com/datasets/meteahishali/aerial-imagery-for-standing-dead-tree-segmentation/data">
<b>Aerial Imagery for Dead Tree Segmentation</b> </a><br>
Multispectral Data for Standing Dead Tree Segmentation
<br><br>
<b>About Dataset</b><br>
We collect the dataset consisting of aerial multispectral image samples from the US. <br>
The aerial orthophotos are obtained between the years 2018-2023 by the National Agriculture Imagery Program [1]. 
Included scenes span multiple states with a ground resolution of 60 cm. <br>
The image samples have four-band data, including near-infrared (NIR) and RGB channels. <br>
The RGB and false color NRG views (NIR-R-G) are shared in .png format. If you desire to utilize the full four-band data, 
you can combine the first channel of NRG with the three-channel RGB images.
<br><br>
The dataset consists of annotations for standing dead trees annotated by our collaborator group of forest health experts. <br>
These ground-truth segmentation masks are located in the masks/ folder with mask_FILENAME.png filename format.
<br><br>
We provide a practical Image-to-Image translation application in the following repository: https://github.com/meteahishali/ADA-Net. 
Moreover, the GitHub repo includes a link to the preprocessed version of the dataset in a .h5 file format, where tree annotations are provided at the individual tree level.
<br><br>
If you use the dataset provided in this repository, please cite the following paper:<br>

M. Ahishali, A. U. Rahman, E. Heinaro, and S. Junttila, "ADA-Net: Attention-Guided Domain Adaptation Network with Contrastive <br>
Learning for Standing Dead Tree Segmentation Using Aerial Imagery," arXiv preprint arXiv:2504.04271, 2025.
<br>
<pre>
@misc{ahishali2025adanet,
  title={ADA-Net: Attention-Guided Domain Adaptation Network with Contrastive Learning for Standing Dead Tree Segmentation Using Aerial Imagery},
  author={Mete Ahishali and Anis Ur Rahman and Einari Heinaro and Samuli Junttila},
  year={2025},
  eprint={2504.04271},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2504.04271 },
}
</pre>
<b>References:</b><br>
[1] "National Agriculture Imagery Program," https://naip-usdaonline.hub.arcgis.com/.
<br>
<br>
<b>License</b><br>
<a href="https://creativecommons.org/licenses/by/4.0/">Attribution 4.0 International (CC BY 4.0</a>
<br>
<br>
<h3>
2 Dead-Tree ImageMask Dataset
</h3>
 If you would like to train this Dead-Tree Segmentation model by yourself,
please down load our dataset <a href="https://drive.google.com/file/d/16TascGIGMtqivQTVSu-gjjKW-jbmubzn/view?usp=sharing">
<b>Augmented-Dead-Tree-ImageMask-Dataset.zip</b>
</a> on the google drive,
expand the downloaded , and put it under <b>./dataset/</b> to be.
<pre>
./dataset
└─Dead-Tree
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>Dead-Tree Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Dead-Tree/Dead-Tree_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is large enough to use for a training set of our segmentation model.
<br><br>

<b>Train_images_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_masks_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<h3>
3 Train TensorflowFlexUNet Model
</h3>
 We trained Dead-Tree TensorflowFlexUNet Model by using the following
<a href="./projects/TensorFlowFlexUNet/Dead-Tree/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Dead-Tree and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters=16</b> and a large <b>base_kernels=(11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorflowUNet.py">TensorflowUNet.py</a> 
and a large num_layers (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
image_width    = 512
image_height   = 512
image_channels = 3
input_normalize = True
normalization  = False

num_classes    = 2

base_filters   = 16
base_kernels  = (11,11)
num_layers    = 8

dropout_rate   = 0.05
dilation       = (1,1)
</pre>

<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>

<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and "dice_coef_multiclass".<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b >Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.5
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b></b><br>
<b>RGB color map</b><br>
rgb color map dict for Dead-Tree 1+1 classes.<br>
<pre>
[mask]
mask_file_format = ".png"
;Dead-Tree 1+1
;                             Dead-Tree: light-brown
rgb_map = {(0,0,0):0, (200, 128, 0):1, }       
</pre>
<b>Epoch change inference callbacks</b><br>
Enabled epoch_change_infer callback.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
epoch_changeinfer        = False
epoch_changeinfer_dir    = "./epoch_changeinfer"
num_infer_images         = 6
</pre>
By using this epoch_change_infer callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> <br> 
<b>Epoch_change_inference output at starting (1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (23,24,25)</b><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/epoch_change_infer_at_middlepoint.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (48,49,50)</b><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>

<br>
In this experiment, the training process was terminated at epoch 50.<br><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/train_console_output_at_epoch50.png" width="880" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Dead-Tree/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/Dead-Tree/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/Dead-Tree</b> folder,<br>
and run the following bat file to evaluate TensorflowFlexUNet model for Dead-Tree.<br>
<pre>
>./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetEvaluator.py  ./train_eval_infer.config
</pre>
Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/evaluate_console_output_at_epoch50.png" width="880" height="auto">
<br><br>Image-Segmentation-Dead-Tree

<a href="./projects/TensorFlowFlexUNet/Dead-Tree/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this Dead-Tree/test was very low, and dice_coef_multiclass  very high as shown below.
<br>
<pre>
categorical_crossentropy,0.0059
dice_coef_multiclass,0.9965
</pre>
<br>
<h3>5 Inference</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/Dead-Tree</b> folder<br>
,and run the following bat file to infer segmentation regions for images by the Trained-TensorflowFlexUNet model for Dead-Tree.<br>
<pre>
>./3.infer.bat
</pre>
This simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Dead-Tree/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for  Dead-Tree  Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the ground truth masks.
<br>
<br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/images/10170.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/masks/10170.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test_output/10170.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/images/10055.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/masks/10055.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test_output/10055.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/images/10182.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/masks/10182.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test_output/10182.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/images/10275.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/masks/10275.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test_output/10275.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/images/10405.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/masks/10405.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test_output/10405.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/images/barrdistorted_1001_0.3_0.3_10201.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test/masks/barrdistorted_1001_0.3_0.3_10201.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Dead-Tree/mini_test_output/barrdistorted_1001_0.3_0.3_10201.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1.  Attention-Guided Domain Adaptation Network (ADA-Net)</b><br>
meteahishali<br>
<a href="https://github.com/meteahishali/ADA-Net">https://github.com/meteahishali/ADA-Net</a>
<br><br>
<b>2. ADA-Net: Attention-Guided Domain Adaptation 
Network with Contrastive Learning for Standing<br>
Dead Tree Segmentation Using Aerial Imagery</b><br>
Mete Ahishali, Anis Ur Rahman, Einari Heinaro, and Samuli Junttila<br>
<a href="https://arxiv.org/pdf/2504.04271">https://arxiv.org/pdf/2504.04271</a>
<br>
<br>
<b>3. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
TensorFlow-FlexUNet-Image-Segmentation-Model
</a>
<br>
<br>
