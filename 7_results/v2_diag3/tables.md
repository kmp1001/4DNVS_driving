## overfit (4): LPIPS / PSNR
| config | all | A | B | C | static | vehicle | A_static | A_vehicle | C_static | C_vehicle | accuracy | completeness |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gen_offset+gen_code | 0.5001 / 18.07 | 0.4549 / 19.31 | 0.5294 / 19.53 | 0.5169 / 17.52 | 0.4909 / 18.47 | 0.5363 / 17.45 | 0.4483 / 19.47 | 0.5176 / 18.58 | 0.5070 / 18.01 | 0.5961 / 16.65 | 0.727 | 0.923 |
| T_offset+gen_code | 0.5001 / 18.08 | 0.4550 / 19.32 | 0.5313 / 19.51 | 0.5156 / 17.54 | 0.4909 / 18.49 | 0.5394 / 17.47 | 0.4484 / 19.48 | 0.5212 / 18.60 | 0.5055 / 18.06 | 0.5995 / 16.63 | 0.727 | 0.918 |
| gen_offset+T_code | 0.4693 / 18.04 | 0.4195 / 19.36 | 0.4848 / 19.94 | 0.4920 / 17.45 | 0.4579 / 18.51 | 0.5283 / 17.29 | 0.4116 / 19.57 | 0.5179 / 18.40 | 0.4801 / 17.98 | 0.5837 / 16.53 | 0.727 | 0.923 |
| T_offset+T_code | 0.4633 / 18.09 | 0.4123 / 19.47 | 0.4794 / 19.90 | 0.4860 / 17.50 | 0.4520 / 18.57 | 0.5255 / 17.32 | 0.4042 / 19.68 | 0.5167 / 18.43 | 0.4748 / 18.06 | 0.5832 / 16.58 | 0.727 | 0.918 |
| gen_offset+gen_code_nogate | 0.5011 / 18.06 | 0.4564 / 19.29 | 0.5301 / 19.54 | 0.5173 / 17.51 | 0.4919 / 18.46 | 0.5364 / 17.42 | 0.4499 / 19.46 | 0.5181 / 18.55 | 0.5076 / 18.01 | 0.5956 / 16.66 | 0.727 | 0.923 |
| T_offset+gen_code_nogate | 0.5008 / 18.08 | 0.4561 / 19.30 | 0.5320 / 19.54 | 0.5159 / 17.53 | 0.4916 / 18.48 | 0.5397 / 17.45 | 0.4496 / 19.46 | 0.5216 / 18.58 | 0.5059 / 18.05 | 0.5991 / 16.64 | 0.727 | 0.918 |
| gen_offset+T_code_nogate | 0.4693 / 18.04 | 0.4197 / 19.35 | 0.4845 / 19.95 | 0.4916 / 17.44 | 0.4579 / 18.50 | 0.5280 / 17.28 | 0.4119 / 19.56 | 0.5183 / 18.38 | 0.4797 / 17.98 | 0.5828 / 16.54 | 0.727 | 0.923 |
| T_offset+T_code_nogate | 0.4633 / 18.09 | 0.4127 / 19.46 | 0.4789 / 19.92 | 0.4857 / 17.50 | 0.4521 / 18.56 | 0.5251 / 17.31 | 0.4048 / 19.67 | 0.5164 / 18.42 | 0.4745 / 18.05 | 0.5822 / 16.59 | 0.727 | 0.918 |

## val nus_0315: LPIPS / PSNR
| config | all | A | B | C | static | vehicle | A_static | A_vehicle | C_static | C_vehicle | accuracy | completeness |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gen_offset+gen_code | 0.6061 / 15.15 | 0.5079 / 17.51 | 0.6050 / 15.78 | 0.5941 / 15.57 | 0.6058 / 15.20 | 0.6193 / 12.22 | 0.4944 / 18.00 | 0.6086 / 12.67 | 0.5937 / 15.63 | 0.6280 / 11.70 | 0.914 | 0.702 |
| T_offset+gen_code | 0.6081 / 15.15 | 0.5097 / 17.41 | 0.6063 / 15.77 | 0.5975 / 15.53 | 0.6081 / 15.20 | 0.6064 / 12.18 | 0.4978 / 17.90 | 0.5950 / 12.60 | 0.5974 / 15.59 | 0.6138 / 11.67 | 0.915 | 0.698 |
| gen_offset+T_code | 0.5649 / 16.13 | 0.4751 / 18.59 | 0.5671 / 16.74 | 0.5496 / 16.36 | 0.5655 / 16.17 | 0.5037 / 13.47 | 0.4679 / 19.07 | 0.4990 / 14.61 | 0.5502 / 16.41 | 0.5096 / 13.10 | 0.914 | 0.702 |
| T_offset+T_code | 0.5604 / 16.24 | 0.4723 / 18.65 | 0.5651 / 16.79 | 0.5414 / 16.48 | 0.5609 / 16.29 | 0.5047 / 13.52 | 0.4676 / 19.12 | 0.5011 / 14.72 | 0.5419 / 16.54 | 0.5072 / 13.19 | 0.915 | 0.698 |
| gen_offset+gen_code_nogate | 0.6065 / 15.19 | 0.5107 / 17.49 | 0.6054 / 15.80 | 0.5942 / 15.60 | 0.6063 / 15.24 | 0.6185 / 12.22 | 0.4968 / 17.98 | 0.6118 / 12.68 | 0.5938 / 15.67 | 0.6271 / 11.70 | 0.914 | 0.702 |
| T_offset+gen_code_nogate | 0.6086 / 15.18 | 0.5126 / 17.38 | 0.6067 / 15.79 | 0.5978 / 15.56 | 0.6086 / 15.23 | 0.6063 / 12.19 | 0.5010 / 17.87 | 0.5938 / 12.61 | 0.5977 / 15.63 | 0.6146 / 11.68 | 0.915 | 0.698 |
| gen_offset+T_code_nogate | 0.5634 / 16.16 | 0.4773 / 18.57 | 0.5654 / 16.79 | 0.5474 / 16.38 | 0.5640 / 16.21 | 0.5018 / 13.48 | 0.4710 / 19.04 | 0.4947 / 14.61 | 0.5481 / 16.44 | 0.5078 / 13.11 | 0.914 | 0.702 |
| T_offset+T_code_nogate | 0.5588 / 16.28 | 0.4751 / 18.62 | 0.5636 / 16.83 | 0.5395 / 16.51 | 0.5593 / 16.32 | 0.5044 / 13.53 | 0.4711 / 19.08 | 0.4997 / 14.73 | 0.5400 / 16.57 | 0.5061 / 13.20 | 0.915 | 0.698 |

## support and generated-vs-teacher error on it
- nus_0120 c1: voxels {'static': 49358, 'object': 649}; static/offset_error_m median 0.099 mean 0.105, static/code_mse_normalised median 0.620 mean 0.771, object/offset_error_m median 0.031 mean 0.038, object/code_mse_normalised median 0.072 mean 0.115; unchanged variant vs B+occ max diff 0.0, same gaussians True
- nus_0315 c2: voxels {'static': 33128, 'object': 1180}; static/offset_error_m median 0.119 mean 0.123, static/code_mse_normalised median 1.306 mean 1.501, object/offset_error_m median 0.101 mean 0.107, object/code_mse_normalised median 1.191 mean 1.323; unchanged variant vs B+occ max diff 0.0, same gaussians True
- nus_0420 c2: voxels {'static': 59355, 'object': 10982}; static/offset_error_m median 0.105 mean 0.110, static/code_mse_normalised median 0.730 mean 0.880, object/offset_error_m median 0.090 mean 0.097, object/code_mse_normalised median 0.436 mean 0.521; unchanged variant vs B+occ max diff 0.0, same gaussians True
- nus_0420 c3: voxels {'static': 42631}; static/offset_error_m median 0.110 mean 0.115, static/code_mse_normalised median 0.546 mean 0.721; unchanged variant vs B+occ max diff 0.0, same gaussians True
- nus_0804 c3: voxels {'static': 25914, 'object': 5915}; static/offset_error_m median 0.113 mean 0.118, static/code_mse_normalised median 0.513 mean 0.634, object/offset_error_m median 0.093 mean 0.098, object/code_mse_normalised median 0.539 mean 0.663; unchanged variant vs B+occ max diff 0.0, same gaussians True
