from nnunetv2.paths import nnUNet_results, nnUNet_raw
import torch
from batchgenerators.utilities.file_and_folder_operations import join
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
import numpy as np
import nibabel as nib
if __name__ == '__main__':

    # instantiate the nnUNetPredictor
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=False,
        use_mirroring=False,
        perform_everything_on_device=True,
        # device=torch.device('cpu'),
        device=torch.device('cuda', 0),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True
    )
    # initializes the network architecture, loads the checkpoint
    predictor.initialize_from_trained_model_folder(
        join(nnUNet_results, 'Dataset999_EC/nnUNetTrainerUMambaEnc__nnUNetPlans__3d_fullres'),
        use_folds=("all",),
        checkpoint_name='checkpoint_best.pth',
    )
    
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    import os
    import re
    def gen_name(root):
        subfold = [name for name in os.listdir(root) if os.path.isdir(os.path.join(root,name))]
        return subfold

    def dice_score(pred,target):
        intersection = np.logical_and(pred==1,target==1).sum()
        dice = (2. * intersection)/(pred.sum()+target.sum()+1e-6)
        return dice
    def iou_score(pred,target):
        intersection = np.logical_and(pred==1,target==1).sum()
        union = np.logical_or(pred,target).sum()
        iou = intersection/(union+1e-6)
        return iou
    from scipy.spatial import cKDTree
    def hau_95(pred,target):
        cor1 = np.column_stack(np.nonzero(pred))
        cor2 = np.column_stack(np.nonzero(target))
        if cor2.size==0 or cor1.size==0:
            return -1
        tree1 = cKDTree(cor1)
        tree2 = cKDTree(cor2)
        dis1,_ = tree1.query(cor2,k=1)
        dis2,_ = tree2.query(cor1,k=1)

        hd95 = max(np.percentile(dis1,95),np.percentile(dis2,95))
        return hd95

    def my_iterator(list_of_input_arrs,list_of_input_props,clinic_file,name):
        clinic_features = torch.load(clinic_file)

        preprocessor = predictor.configuration_manager.preprocessor_class(verbose=predictor.verbose)
        for a, p in zip(list_of_input_arrs, list_of_input_props):
            data, seg = preprocessor.run_case_npy(a,
                                                  None,
                                                  p,
                                                  predictor.plans_manager,
                                                  predictor.configuration_manager,
                                                  predictor.dataset_json)

            # image_name = os.path.basename(a)
            image_name = name
            print(image_name)
            try:
                clinic = clinic_features[image_name]
            except:
                image_name = name.replace(" ","_")
                clinic = clinic_features[image_name]
            clinic_tensor = clinic.unsqueeze(0)
            clinic_tensor = clinic_tensor.to(torch.float16).contiguous().pin_memory()
            # print(clinic_tensor.shape)
            data = torch.from_numpy(data)
            yield {'data': data.contiguous().pin_memory(), 'data_properties': p, 'ofile': None,'clinic':clinic_tensor}
    #
    #
    dice = 0
    dice_all = {}
    root = join(nnUNet_raw,"EC_Before_Test")
    names = gen_name(root)
    for i in range(len(names)):
        name = names[i]
        subfolder = join(root,name)
        pattern = re.compile(r'^s_r_.+\.nii$')
        pattern_mask = re.compile(r'^s_r_.+\.nii.gz$')
        for fname in os.listdir(subfolder):
            if pattern.match(fname):
                image_name = join(subfolder,fname)
            if pattern_mask.match(fname):
                mask_name = join(subfolder,fname)

        img, props = SimpleITKIO().read_images([image_name])
        ret = predictor.predict_from_data_iterator(my_iterator([img], [props],join(nnUNet_raw,"txt_encoding_test.pth"),name),
                                                   save_probabilities=False, num_processes_segmentation_export=3)



        # print(np.count_nonzero(ret[0]))
        mask = (ret[0]>0).astype(np.uint8)
        mask = np.transpose(mask,(2,1,0))

        nii_img = nib.Nifti1Image(mask,affine=np.eye(4))
        nib.save(nii_img,join(subfolder, 'pred.nii'))

        target = nib.load(mask_name)
        target = target.get_fdata()
        # print(target.size())
        dice = dice_score(mask,target)
        IOU = iou_score(mask,target)
        hd95 = hau_95(mask,target)
        dice_all[name] = [dice,IOU,hd95]
        print(dice_score(mask,target))

    import csv

    with open(join(nnUNet_raw,"dice_test.csv"),mode="w") as file:
        writer = csv.writer(file)
        writer.writerow(['Name',"dice","IOU","hd95"])
        for key,val in dice_all.items():
            writer.writerow([key]+val)



