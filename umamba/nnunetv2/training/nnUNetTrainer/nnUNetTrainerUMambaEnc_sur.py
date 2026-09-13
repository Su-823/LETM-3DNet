# from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
# from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
# from torch import nn, autocast
# from nnunetv2.nets.UMambaEnc_3d_sur import get_umamba_enc_3d_from_plans
# from nnunetv2.nets.UMambaEnc_2d import get_umamba_enc_2d_from_plans
# from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
# import torch
# from torchmtlr import mtlr_neg_log_likelihood, mtlr_risk
# from lifelines.utils import concordance_index
# from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
# from nnunetv2.utilities.collate_outputs import collate_outputs
# import numpy as np
# from time import time
# from batchgenerators.utilities.file_and_folder_operations import join, isfile
# import sys
# import os
# from nnunetv2.utilities.helpers import empty_cache, dummy_context
#
# class nnUNetTrainerUMambaEnc_sur(nnUNetTrainer):
#     @staticmethod
#     def build_network_architecture(plans_manager: PlansManager,
#                                    dataset_json,
#                                    configuration_manager: ConfigurationManager,
#                                    num_input_channels,
#                                    enable_deep_supervision: bool = True) -> nn.Module:
#
#         if len(configuration_manager.patch_size) == 2:
#             model = get_umamba_enc_2d_from_plans(plans_manager, dataset_json, configuration_manager,
#                                                  num_input_channels, deep_supervision=enable_deep_supervision)
#         elif len(configuration_manager.patch_size) == 3:
#             model = get_umamba_enc_3d_from_plans(plans_manager, dataset_json, configuration_manager,
#                                                  num_input_channels, deep_supervision=enable_deep_supervision)
#         else:
#             raise NotImplementedError("Only 2D and 3D models are supported")
#
#         print("UMambaEnc: {}".format(model))
#
#         return model
#
#     def train_step(self, batch: dict) -> dict:
#         clinic_ori = batch['clinic_ori']
#         survival_target = batch['survival']
#         clinic_ori = torch.tensor(clinic_ori)
#         survival_target = torch.tensor(survival_target)
#         # print(clinic.shape)
#
#         clinic_ori = clinic_ori.to(self.device, non_blocking=True)
#         survival_target = survival_target.to(self.device, non_blocking=True)
#
#
#         self.optimizer.zero_grad(set_to_none=True)
#         # Autocast is a little bitch.
#         # If the device_type is 'cpu' then it's slow as heck and needs to be disabled.
#         # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
#         # So autocast will only be active if we have a cuda device.
#         with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
#             logits = self.network(clinic_ori)
#             nll_loss = mtlr_neg_log_likelihood(logits,survival_target,self.network,C1=1,average=True)
#             # print(f"The nll_log {logits}")
#             # print(f"The nll_loss {nll_loss}")
#
#         if self.grad_scaler is not None:
#             self.grad_scaler.scale(nll_loss).backward()
#             self.grad_scaler.unscale_(self.optimizer)
#             torch.nn.utils.clip_grad_norm_(self.network.parameters(), 6)
#             self.grad_scaler.step(self.optimizer)
#             self.grad_scaler.update()
#         else:
#             nll_loss.backward()
#             torch.nn.utils.clip_grad_norm_(self.network.parameters(), 6)
#             self.optimizer.step()
#         return {'nll_loss': nll_loss.detach().cpu().numpy()}
#         # return {'loss': l.detach().cpu().numpy()}
#
#     def validation_step(self, batch: dict) -> dict:
#         clinic_ori = batch['clinic_ori']
#         survival_target = batch['survival']
#         true_time = batch['time']
#         true_event = batch['event']
#
#
#         clinic_ori = torch.tensor(clinic_ori)
#         survival_target = torch.tensor(survival_target)
#
#         clinic_ori = clinic_ori.to(self.device, non_blocking=True)
#         survival_target = survival_target.to(self.device, non_blocking=True)
#
#         # Autocast is a little bitch.
#         # If the device_type is 'cpu' then it's slow as heck and needs to be disabled.
#         # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
#         # So autocast will only be active if we have a cuda device.
#         with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
#             logits = self.network(clinic_ori)
#             # print(f"output of val: {logits}")
#             # del data
#             nll_loss = mtlr_neg_log_likelihood(logits, survival_target, self.network, C1=1, average=True)
#
#         return {'time':true_time,'event':true_event,'logits':logits.cpu().numpy(),'nll_loss':nll_loss.detach().cpu().numpy()}
#         # return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}
#
#     def get_tr_and_val_datasets(self):
#         # create dataset split
#         tr_keys, val_keys = self.do_split()
#
#         # load the datasets for training and validation. Note that we always draw random samples so we really don't
#         # care about distributing training cases across GPUs.
#         # clinic_tr = '/home/sribd/Desktop/WANGYIFAN/umamba/U-Mamba-main/data/EC_tr_index.csv'
#         # clinic_ts = '/home/sribd/Desktop/WANGYIFAN/umamba/U-Mamba-main/data/EC_ts_index.csv'
#         clinic_all = '/home/sribd/Desktop/WANGYIFAN/umamba/U-Mamba-main/data/EC_index_nor_sur.csv'
#         print(self.preprocessed_dataset_folder)
#         dataset_tr = nnUNetDataset(self.preprocessed_dataset_folder, tr_keys,
#                                    folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage,
#                                    num_images_properties_loading_threshold=0, csv_file=clinic_all)
#         dataset_val = nnUNetDataset(self.preprocessed_dataset_folder, val_keys,
#                                     folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage,
#                                     num_images_properties_loading_threshold=0, csv_file=clinic_all)
#         return dataset_tr, dataset_val
#
#     def on_validation_epoch_end(self, val_outputs):
#         outputs_collated = collate_outputs(val_outputs)
#
#         nll_loss = np.nanmean(outputs_collated['nll_loss'])
#         self.logger.log('nll_loss_val', nll_loss, self.current_epoch)
#
#         true_time = torch.cat([torch.tensor(x["time"]) for x in val_outputs])
#         true_event = torch.cat([torch.tensor(x["event"]) for x in val_outputs])
#         logits = torch.cat([torch.tensor(x["logits"]) for x in val_outputs])
#         ci_event = -1
#         try:
#             pred_risk = mtlr_risk(logits.float()).detach().numpy()
#             ci_event = concordance_index(true_time, -pred_risk, event_observed=true_event)
#         except:
#             print('The output of model has nan!')
#         self.logger.log('c_index', ci_event, self.current_epoch)
#
#
#
#     def on_train_epoch_end(self, train_outputs):
#         outputs = collate_outputs(train_outputs)
#         nll_loss = np.nanmean(outputs['nll_loss'])
#         self.logger.log('nll_loss_tr', nll_loss, self.current_epoch)
#
#     def on_epoch_end(self):
#         self.logger.log('epoch_end_timestamps', time(), self.current_epoch)
#         self.print_to_log_file('nll_loss_tr', np.round(self.logger.my_fantastic_logging['nll_loss_tr'][-1], decimals=4))
#         self.print_to_log_file('nll_loss_val',np.round(self.logger.my_fantastic_logging['nll_loss_val'][-1], decimals=4))
#         self.print_to_log_file('c_index', np.round(self.logger.my_fantastic_logging['c_index'][-1], decimals=4))
#
#         self.print_to_log_file(
#             f"Epoch time: {np.round(self.logger.my_fantastic_logging['epoch_end_timestamps'][-1] - self.logger.my_fantastic_logging['epoch_start_timestamps'][-1], decimals=2)} s")
#
#         # handling periodic checkpointing
#         current_epoch = self.current_epoch
#         if (current_epoch + 1) % self.save_every == 0 and current_epoch != (self.num_epochs - 1):
#             self.save_checkpoint(join(self.output_folder, 'checkpoint_latest_sur.pth'))
#
#         if self.local_rank == 0:
#             self.logger.plot_progress_png(self.output_folder)
#
#         self.current_epoch += 1
#
#     def on_train_end(self):
#         # dirty hack because on_epoch_end increments the epoch counter and this is executed afterwards.
#         # This will lead to the wrong current epoch to be stored
#         self.current_epoch -= 1
#         self.save_checkpoint(join(self.output_folder, "checkpoint_final_sur.pth"))
#         self.current_epoch += 1
#
#         # now we can delete latest
#         if self.local_rank == 0 and isfile(join(self.output_folder, "checkpoint_latest_sur.pth")):
#             os.remove(join(self.output_folder, "checkpoint_latest_sur.pth"))
#
#         # shut down dataloaders
#         old_stdout = sys.stdout
#         with open(os.devnull, 'w') as f:
#             sys.stdout = f
#             if self.dataloader_train is not None:
#                 self.dataloader_train._finish()
#             if self.dataloader_val is not None:
#                 self.dataloader_val._finish()
#             sys.stdout = old_stdout
#
#         empty_cache(self.device)
#         self.print_to_log_file("Training done.")
