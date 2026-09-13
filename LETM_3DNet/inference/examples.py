import pandas as pd

from nnunetv2.paths import nnUNet_results, nnUNet_raw
import torch
from batchgenerators.utilities.file_and_folder_operations import join
from nnunetv2.inference.predict_from_raw_data_1 import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
import numpy as np
import nibabel as nib
if __name__ == '__main__':


    # nnUNetv2_predict -d 3 -f 0 -c 3d_lowres -i imagesTs -o imagesTs_predlowres --continue_prediction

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
        use_folds=("all_past"),
        checkpoint_name='checkpoint_best_tl.pth',
    )
    # variant 1: give input and output folders
    # predictor.predict_from_files(join(nnUNet_raw, 'Dataset003_Liver/imagesTs'),
    #                              join(nnUNet_raw, 'Dataset003_Liver/imagesTs_predlowres'),
    #                              save_probabilities=False, overwrite=False,
    #                              num_processes_preprocessing=2, num_processes_segmentation_export=2,
    #                              folder_with_segs_from_prev_stage=None, num_parts=1, part_id=0)

    # variant 2, use list of files as inputs. Note how we use nested lists!!!
    # indir = join(nnUNet_raw, 'Dataset003_Liver/imagesTs')
    # outdir = join(nnUNet_raw, 'Dataset003_Liver/imagesTs_predlowres')
    # predictor.predict_from_files([[join(indir, 'liver_152_0000.nii.gz')],
    #                               [join(indir, 'liver_142_0000.nii.gz')]],
    #                              [join(outdir, 'liver_152.nii.gz'),
    #                               join(outdir, 'liver_142.nii.gz')],
    #                              save_probabilities=False, overwrite=True,
    #                              num_processes_preprocessing=2, num_processes_segmentation_export=2,
    #                              folder_with_segs_from_prev_stage=None, num_parts=1, part_id=0)
    #
    # # variant 2.5, returns segmentations
    # indir = join(nnUNet_raw, 'Dataset003_Liver/imagesTs')
    # predicted_segmentations = predictor.predict_from_files([[join(indir, 'liver_152_0000.nii.gz')],
    #                                                         [join(indir, 'liver_142_0000.nii.gz')]],
    #                                                        None,
    #                                                        save_probabilities=True, overwrite=True,
    #                                                        num_processes_preprocessing=2,
    #                                                        num_processes_segmentation_export=2,
    #                                                        folder_with_segs_from_prev_stage=None, num_parts=1,
    #                                                        part_id=0)
    #
    # # predict several npy images
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    #

    # img2, props2 = SimpleITKIO().read_images([join(nnUNet_raw, 'Dataset003_Liver/imagesTs/liver_146_0000.nii.gz')])
    # img3, props3 = SimpleITKIO().read_images([join(nnUNet_raw, 'Dataset003_Liver/imagesTs/liver_145_0000.nii.gz')])
    # img4, props4 = SimpleITKIO().read_images([join(nnUNet_raw, 'Dataset003_Liver/imagesTs/liver_144_0000.nii.gz')])
    # we do not set output files so that the segmentations will be returned. You can of course also specify output
    # files instead (no return value on that case)
    # ret = predictor.predict_from_list_of_npy_arrays([img, img2, img3, img4],
    #                                                 None,
    #                                                 [props, props2, props3, props4],
    #                                                 None, 2, save_probabilities=False,
    #                                                 num_processes_segmentation_export=2)
    #
    # # predict a single numpy array
    # img, props = SimpleITKIO().read_images([join(nnUNet_raw, 'Dataset003_Liver/imagesTs/liver_147_0000.nii.gz')])
    # ret = predictor.predict_single_npy_array(img, props, None, None, True)
    #
    # # custom iterator
    #
    # img, props = SimpleITKIO().read_images([join(nnUNet_raw, 'Dataset003_Liver/imagesTs/liver_147_0000.nii.gz')])
    # img2, props2 = SimpleITKIO().read_images([join(nnUNet_raw, 'Dataset003_Liver/imagesTs/liver_146_0000.nii.gz')])
    # img3, props3 = SimpleITKIO().read_images([join(nnUNet_raw, 'Dataset003_Liver/imagesTs/liver_145_0000.nii.gz')])
    # img4, props4 = SimpleITKIO().read_images([join(nnUNet_raw, 'Dataset003_Liver/imagesTs/liver_144_0000.nii.gz')])
    #
    #
    # # each element returned by data_iterator must be a dict with 'data', 'ofile' and 'data_properties' keys!
    # # If 'ofile' is None, the result will be returned instead of written to a file
    # # the iterator is responsible for performing the correct preprocessing!
    # # note how the iterator here does not use multiprocessing -> preprocessing will be done in the main thread!
    # # take a look at the default iterators for predict_from_files and predict_from_list_of_npy_arrays
    # # (they both use predictor.predict_from_data_iterator) for inspiration!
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
                # continue
                image_name = name.replace(" ","_")
                clinic = clinic_features[image_name]

            clinic_tensor = clinic.unsqueeze(0)
            clinic_tensor = clinic_tensor.to('cpu').to(torch.float16).contiguous().pin_memory()
            # clinic_tensor = clinic_tensor.contiguous().pin_memory()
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
        domain = pd.read_csv(join(nnUNet_raw,"dice_test_after_cos083o_filtered_above07.csv"))
        domain = set(domain['Name'].astype(str))
        # if name in domain:
        try:
        # if True:
            subfolder = join(root,name)
            pattern = re.compile(r'^s_r_.+\.nii$')
            pattern_mask = re.compile(r'^s_r_.+\.nii.gz$')
            for fname in os.listdir(subfolder):
                if pattern.match(fname):
                    image_name = join(subfolder,fname)
                if pattern_mask.match(fname):
                    mask_name = join(subfolder,fname)

            start_memory = torch.cuda.memory_allocated()

            img, props = SimpleITKIO().read_images([image_name])
            ret = predictor.predict_from_data_iterator(my_iterator([img], [props],join(nnUNet_raw,"tinybert_encoding_before_tl.pth"),name),
                                                       save_probabilities=False, num_processes_segmentation_export=3)



            # print(np.count_nonzero(ret[0]))
            mask = (ret[0]>0).astype(np.uint8)
            mask = np.transpose(mask,(2,1,0))
            # mask_flip = np.flip(mask,axis=1)
            # label_msk = np.argmax(ret,axis=0).astype(np.uint8)
            # print(np.max(label_msk))
            nii_img = nib.Nifti1Image(mask,affine=np.eye(4))
            nib.save(nii_img,join(subfolder, 'pred_tiny_tl_before.nii'))

            target = nib.load(mask_name)
            target = target.get_fdata()
            # print(target.size())
            dice = dice_score(mask,target)
            IOU = iou_score(mask,target)
            hd95 = hau_95(mask,target)
            dice_all[name] = [dice,IOU,hd95]
            print(dice_score(mask,target))
            end_memory = torch.cuda.memory_allocated()
            total_memory_reserved = torch.cuda.memory_reserved()
        except Exception as e:
            print(f"Error processing {name}: {e}")
            continue

        # print(f"Memory allocated before model run: {start_memory / (1024 ** 3):.2f} GiB")
        # print(f"Memory allocated after model run: {end_memory / (1024 ** 3):.2f} GiB")
        # print(f"Total memory reserved by PyTorch: {total_memory_reserved / (1024 ** 3):.2f} GiB")
        # print(f"Memory used by the model: {(end_memory - start_memory) / (1024 ** 3):.2f} GiB")
        #
        # print("**********************************************************************************")
        #
        # print(f"Memory allocated before model run: {start_memory / (1024 ** 2):.2f} MiB")
        # print(f"Memory allocated after model run: {end_memory / (1024 ** 2):.2f} MiB")
        # print(f"Total memory reserved by PyTorch: {total_memory_reserved / (1024 ** 2):.2f} MiB")
        # print(f"Memory used by the model: {(end_memory - start_memory) / (1024 ** 2):.2f} MiB")
    import csv
    # mean_dice = np.mean(list(dice_all.values()))
    # print(f"final_result: {mean_dice}")
    # with open(join(nnUNet_raw,"dice_test_ec_before_tiny_tl.csv"),mode="w") as file:
    #     writer = csv.writer(file)
    #     writer.writerow(['Name',"dice","IOU","hd95"])
    #     for key,val in dice_all.items():
    #         writer.writerow([key]+val)
        # writer.writerow(["mean",mean_dice])



