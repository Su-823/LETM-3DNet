from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from torch import nn,autocast
from nnunetv2.nets.UMambaEnc_3d import get_umamba_enc_3d_from_plans
from nnunetv2.nets.UMambaEnc_2d import get_umamba_enc_2d_from_plans
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
import torch
from lifelines.utils import concordance_index
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
from nnunetv2.utilities.collate_outputs import collate_outputs
import numpy as np
from torch import distributed as dist
import torch.nn.functional as F
class nnUNetTrainerUMambaEnc(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   dataset_json,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:

        if len(configuration_manager.patch_size) == 2:
            model = get_umamba_enc_2d_from_plans(plans_manager, dataset_json, configuration_manager,
                                          num_input_channels, deep_supervision=enable_deep_supervision)
        elif len(configuration_manager.patch_size) == 3:
            model = get_umamba_enc_3d_from_plans(plans_manager, dataset_json, configuration_manager,
                                          num_input_channels, deep_supervision=enable_deep_supervision)
        else:
            raise NotImplementedError("Only 2D and 3D models are supported")

        
        print("UMambaEnc: {}".format(model))

        return model
    def cos_loss(self,v,t):
        cos = F.cosine_similarity(v,t,dim=-1)
        return 1-cos.mean()
    def multi_cos_loss(self,v_list,t_list,weights):
        losses = []
        for i in range(5):
            loss = self.cos_loss(v_list[i],t_list[i])
            losses.append(loss)
        if weights is None:
            weights = [1/5]*5
        else:
            weights = torch.Tensor(weights,device=v_list.device)
        total_loss = sum(w*l for w,l in zip(weights,losses))
        return total_loss
    def train_step(self, batch: dict,step=None) -> dict:
        data = batch['data']
        target = batch['target']
        clinic = batch['clinic']
        # clinic_ori = batch['clinic_ori']
        # survival_target = batch['survival']
        clinic = torch.tensor(clinic)
        # clinic_ori = torch.tensor(clinic_ori)
        # survival_target = torch.tensor(survival_target)
        # print(clinic.shape)
        data = data.to(self.device, non_blocking=True)
        clinic = clinic.to(self.device,non_blocking=True)
        # clinic_ori = clinic_ori.to(self.device,non_blocking=True)
        # survival_target = survival_target.to(self.device,non_blocking=True)

        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        # Autocast is a little bitch.
        # If the device_type is 'cpu' then it's slow as heck and needs to be disabled.
        # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
        # So autocast will only be active if we have a cuda device.
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            # output,logits = self.network(data, clinic, clinic_ori)
            # output = self.network(data, clinic, clinic_ori)
            output,v_list,t_list = self.network(data,clinic)
            # del data
            l = self.loss(output, target,step=step)
            cos = self.multi_cos_loss(v_list,t_list,None)
            l = l+0.8*cos
            # print(f"the l loss {l}")
            # print(survival_target.shape)
            # nll_loss = mtlr_neg_log_likelihood(logits,survival_target,self.network,C1=1,average=True)
            # print(f"The nll_loss {nll_loss}")
            # l = 0.1*nll_loss+0.9*l

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 6)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 6)
            self.optimizer.step()
        # with torch.no_grad():
        #     for param in self.network.parameters():
        #         param.copy_(0.99*param+(1-0.99)*param.detach())
        # return {'loss': l.detach().cpu().numpy(),'nll_loss': nll_loss.detach().cpu().numpy()}
        return {'loss': l.detach().cpu().numpy()}

    def validation_step(self, batch: dict,step=None) -> dict:
        data = batch['data']
        target = batch['target']
        clinic = batch['clinic']
        # clinic_ori = batch['clinic_ori']
        # survival_target = batch['survival']
        # true_time = batch['time']
        # true_event = batch['event']
        clinic = torch.tensor(clinic)
        # clinic_ori = torch.tensor(clinic_ori)
        # survival_target = torch.tensor(survival_target)
        data = data.to(self.device, non_blocking=True)
        clinic = clinic.to(self.device, non_blocking=True)
        # clinic_ori = clinic_ori.to(self.device, non_blocking=True)
        # survival_target = survival_target.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        # Autocast is a little bitch.
        # If the device_type is 'cpu' then it's slow as heck and needs to be disabled.
        # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
        # So autocast will only be active if we have a cuda device.
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            # output,logits = self.network(data,clinic,clinic_ori)
            # output = self.network(data, clinic, clinic_ori)
            output,v_list,t_list = self.network(data,clinic)
            del data
            l = self.loss(output, target,step=step)
            cos = self.multi_cos_loss(v_list,t_list,None)
            l = l+0.8*cos
            # nll_loss = mtlr_neg_log_likelihood(logits, survival_target, self.network, C1=1, average=True)
            # l = 0.1 * nll_loss + 0.9 * l

        # we only need the output with the highest output resolution (if DS enabled)
        if self.enable_deep_supervision:
            output = output[0]
            target = target[0]

        # the following is needed for online evaluation. Fake dice (green line)
        axes = [0] + list(range(2, output.ndim))

        if self.label_manager.has_regions:
            predicted_segmentation_onehot = (torch.sigmoid(output) > 0.5).long()
        else:
            # no need for softmax
            output_seg = output.argmax(1)[:, None]
            predicted_segmentation_onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float32)
            predicted_segmentation_onehot.scatter_(1, output_seg, 1)
            del output_seg

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                # CAREFUL that you don't rely on target after this line!
                target[target == self.label_manager.ignore_label] = 0
            else:
                mask = 1 - target[:, -1:]
                # CAREFUL that you don't rely on target after this line!
                target = target[:, :-1]
        else:
            mask = None

        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)

        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        if not self.label_manager.has_regions:
            # if we train with regions all segmentation heads predict some kind of foreground. In conventional
            # (softmax training) there needs tobe one output for the background. We are not interested in the
            # background Dice
            # [1:] in order to remove background
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        # return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard,'time':true_time,'event':true_event,'logits':logits.cpu().numpy(),'nll_loss':nll_loss.detach().cpu().numpy()}
        return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}

    def get_tr_and_val_datasets(self):
        # create dataset split
        tr_keys, val_keys = self.do_split()

        # load the datasets for training and validation. Note that we always draw random samples so we really don't
        # care about distributing training cases across GPUs.
        # clinic_tr = '/home/sribd/Desktop/WANGYIFAN/umamba/U-Mamba-main/data/EC_tr_index.csv'
        # clinic_ts = '/home/sribd/Desktop/WANGYIFAN/umamba/U-Mamba-main/data/EC_ts_index.csv'
        clinic_all = '~/Desktop/LATM_ECS/data/nnUNet_raw/EC_index.csv'
        embeding_data = "~/Desktop/LATM_ECS/data/nnUNet_raw/txt_encoding.pth"
        print(self.preprocessed_dataset_folder)
        dataset_tr = nnUNetDataset(self.preprocessed_dataset_folder, tr_keys,
                                   folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage,
                                   num_images_properties_loading_threshold=0,csv_file=clinic_all,embeding_data=embeding_data)
        dataset_val = nnUNetDataset(self.preprocessed_dataset_folder, val_keys,
                                    folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage,
                                    num_images_properties_loading_threshold=0,csv_file=clinic_all,embeding_data=embeding_data)
        return dataset_tr, dataset_val

    def on_validation_epoch_end(self, val_outputs):
        outputs_collated = collate_outputs(val_outputs)
        tp = np.sum(outputs_collated['tp_hard'], 0)
        fp = np.sum(outputs_collated['fp_hard'], 0)
        fn = np.sum(outputs_collated['fn_hard'], 0)

        # true_time = torch.cat([torch.tensor(x["time"]) for x in val_outputs])
        # true_event = torch.cat([torch.tensor(x["event"]) for x in val_outputs])
        # logits = torch.cat([torch.tensor(x["logits"]) for x in val_outputs])
        # ci_event = -1
        # try:
        #     pred_risk = mtlr_risk(logits.float()).detach().numpy()
        #     ci_event = concordance_index(true_time, -pred_risk, event_observed=true_event)
        # except:
        #     print('The output of model has nan!')
        # self.logger.log('c_index', ci_event, self.current_epoch)

        if self.is_ddp:
            world_size = dist.get_world_size()

            tps = [None for _ in range(world_size)]
            dist.all_gather_object(tps, tp)
            tp = np.vstack([i[None] for i in tps]).sum(0)

            fps = [None for _ in range(world_size)]
            dist.all_gather_object(fps, fp)
            fp = np.vstack([i[None] for i in fps]).sum(0)

            fns = [None for _ in range(world_size)]
            dist.all_gather_object(fns, fn)
            fn = np.vstack([i[None] for i in fns]).sum(0)

            losses_val = [None for _ in range(world_size)]
            dist.all_gather_object(losses_val, outputs_collated['loss'])
            loss_here = np.nanmean(np.vstack(losses_val))
        else:
            loss_here = np.nanmean(outputs_collated['loss'])
        # nll_loss = np.nanmean(outputs_collated['nll_loss'])

        global_dc_per_class = [i for i in [2 * i / (2 * i + j + k) for i, j, k in zip(tp, fp, fn)]]
        mean_fg_dice = np.nanmean(global_dc_per_class)


        self.logger.log('mean_fg_dice', mean_fg_dice, self.current_epoch)
        self.logger.log('dice_per_class_or_region', global_dc_per_class, self.current_epoch)
        self.logger.log('val_losses', loss_here, self.current_epoch)
        # self.logger.log('nll_loss_val', nll_loss, self.current_epoch)

    def run_training(self):
        self.on_train_start()

        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()

            self.on_train_epoch_start()
            train_outputs = []
            for batch_id in range(self.num_iterations_per_epoch):
                train_outputs.append(self.train_step(next(self.dataloader_train),step=epoch))
            self.on_train_epoch_end(train_outputs)

            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for batch_id in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val),step=epoch))
                self.on_validation_epoch_end(val_outputs)

            self.on_epoch_end()

        self.on_train_end()


