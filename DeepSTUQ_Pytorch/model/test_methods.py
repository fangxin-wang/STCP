import torch
import torch.nn as nn
import numpy as np
from lib.utils import enable_dropout
from lib.metrics import All_Metrics
from tqdm import tqdm 

####======MC+Heter========####
def combined_test(model,num_samples,args, data_loader, scaler, T=torch.zeros(1).cuda(), logger=None, path=None):
    model.eval()
    enable_dropout(model)
    nll_fun = nn.GaussianNLLLoss()
    y_true = []
    with torch.no_grad():
        for batch_idx, (_, target) in enumerate(data_loader):
            label = target[..., :args.output_dim]
            y_true.append(label)
    y_true = scaler.inverse_transform(torch.cat(y_true, dim=0)).squeeze(3)
    
    mc_mus = torch.empty(0, y_true.size(0), y_true.size(1), y_true.size(2)).cuda()
    mc_log_vars = torch.empty(0, y_true.size(0),y_true.size(1), y_true.size(2)).cuda()
    
    with torch.no_grad():
        for i in tqdm(range(num_samples)):
            mu_pred = []
            log_var_pred = []
            for batch_idx, (data, _) in enumerate(data_loader):
                data = data[..., :args.input_dim]
                mu, log_var = model.forward(data, target, teacher_forcing_ratio=0)
                #print(mu.size())
                mu_pred.append(mu.squeeze(3))
                log_var_pred.append(log_var.squeeze(3))
        
            if args.real_value:
                mu_pred = torch.cat(mu_pred, dim=0)
            else:
                mu_pred = scaler.inverse_transform(torch.cat(mu_pred, dim=0))     
            log_var_pred = torch.cat(log_var_pred, dim=0)    

            #print(mc_mus.size(),mu_pred.size())    
            mc_mus = torch.vstack((mc_mus,mu_pred.unsqueeze(0)))   
            mc_log_vars = torch.vstack((mc_log_vars,log_var_pred.unsqueeze(0))) 
    
    temperature = torch.exp(T)     
    y_pred = torch.mean(mc_mus, axis=0)
    total_var = torch.var(mc_mus, axis=0)+torch.exp(torch.mean(mc_log_vars, axis=0))/temperature   
    total_std = total_var**0.5 
    
    mpiw = 2*1.96*torch.mean(total_std)    
    nll = nll_fun(y_pred.ravel(), y_true.ravel(), total_var.ravel())
    lower_bound = y_pred-1.96*total_std
    upper_bound = y_pred+1.96*total_std
    in_num = torch.sum((y_true >= lower_bound)&(y_true <= upper_bound ))
    picp = in_num/(y_true.size(0)*y_true.size(1)*y_true.size(2))
    
    # Calculate standard metrics
    mae, rmse, mape, rrse, corr = All_Metrics(y_pred, y_true, 0, 1)
    
    print("Average Horizon, MAE: {:.4f}, RMSE: {:.4f}, MAPE: {:.4f}%,  NLL: {:.4f}, \
PICP: {:.4f}%, MPIW: {:.4f}".format(mae, rmse, mape*100, nll, picp*100, mpiw))  


def combined_test_with_geometric_inefficiency(model, num_samples, args, data_loader, scaler, T=torch.zeros(1).cuda(), logger=None, path=None):
    """
    Test method that reports geometric mean of inefficiency in addition to standard metrics.
    
    Inefficiency is computed as the geometric mean of (upper_bound - lower_bound) for each time step,
    which is the n-th root of the product of interval widths across all nodes for each time step.
    """
    model.eval()
    enable_dropout(model)
    nll_fun = nn.GaussianNLLLoss()
    y_true = []
    with torch.no_grad():
        for batch_idx, (_, target) in enumerate(data_loader):
            label = target[..., :args.output_dim]
            y_true.append(label)
    y_true = scaler.inverse_transform(torch.cat(y_true, dim=0)).squeeze(3)
    
    mc_mus = torch.empty(0, y_true.size(0), y_true.size(1), y_true.size(2)).cuda()
    mc_log_vars = torch.empty(0, y_true.size(0),y_true.size(1), y_true.size(2)).cuda()
    
    with torch.no_grad():
        for i in tqdm(range(num_samples)):
            mu_pred = []
            log_var_pred = []
            for batch_idx, (data, _) in enumerate(data_loader):
                data = data[..., :args.input_dim]
                mu, log_var = model.forward(data, target, teacher_forcing_ratio=0)
                mu_pred.append(mu.squeeze(3))
                log_var_pred.append(log_var.squeeze(3))
        
            if args.real_value:
                mu_pred = torch.cat(mu_pred, dim=0)
            else:
                mu_pred = scaler.inverse_transform(torch.cat(mu_pred, dim=0))     
            log_var_pred = torch.cat(log_var_pred, dim=0)    

            mc_mus = torch.vstack((mc_mus,mu_pred.unsqueeze(0)))   
            mc_log_vars = torch.vstack((mc_log_vars,log_var_pred.unsqueeze(0))) 
    
    temperature = torch.exp(T)     
    y_pred = torch.mean(mc_mus, axis=0)
    total_var = torch.var(mc_mus, axis=0)+torch.exp(torch.mean(mc_log_vars, axis=0))/temperature   
    total_std = total_var**0.5 
    
    # Standard metrics
    mpiw = 2*1.96*torch.mean(total_std)    
    nll = nll_fun(y_pred.ravel(), y_true.ravel(), total_var.ravel())
    lower_bound = y_pred-1.96*total_std
    upper_bound = y_pred+1.96*total_std
    in_num = torch.sum((y_true >= lower_bound)&(y_true <= upper_bound ))
    picp = in_num/(y_true.size(0)*y_true.size(1)*y_true.size(2))
    
    # Calculate standard metrics
    mae, rmse, mape, rrse, corr = All_Metrics(y_pred, y_true, 0, 1)
    
    # Calculate geometric mean inefficiency
    interval_widths = upper_bound - lower_bound  # Shape: [time_steps, nodes, horizons]
    
    # For each time step, compute geometric mean across nodes and horizons
    geometric_inefficiencies = []
    for t in range(interval_widths.size(0)): # For each time step
        time_step_widths = interval_widths[t]  # Shape: [nodes, horizons] 
        
        # Flatten and compute geometric mean (product^(1/n))
        flattened_widths = time_step_widths.flatten()
        # Add small epsilon to avoid log(0) issues
        eps = 1e-8
        flattened_widths = torch.clamp(flattened_widths, min=eps)
        
        # Geometric mean = exp(mean(log(x)))
        geometric_mean = torch.exp(torch.mean(torch.log(flattened_widths)))
        geometric_inefficiencies.append(geometric_mean.item())
    
    # Convert to numpy for easier statistics computation
    geometric_inefficiencies = np.array(geometric_inefficiencies)
    
    # Compute mean and standard deviation of geometric inefficiencies
    geo_mean_inefficiency = np.mean(geometric_inefficiencies)
    geo_std_inefficiency = np.std(geometric_inefficiencies)
    
    print("=== Standard Metrics ===")
    print("Average Horizon, MAE: {:.4f}, RMSE: {:.4f}, MAPE: {:.4f}%".format(mae, rmse, mape*100))
    print("NLL: {:.4f}, PICP: {:.4f}%, MPIW: {:.4f}".format(nll, picp*100, mpiw))
    
    print("\n=== Geometric Mean Inefficiency Metrics ===")
    print("Average Geometric Mean Inefficiency: {:.4f}".format(geo_mean_inefficiency))
    print("Std Dev of Geometric Mean Inefficiency: {:.4f}".format(geo_std_inefficiency))
    print("Min Geometric Mean Inefficiency: {:.4f}".format(np.min(geometric_inefficiencies)))
    print("Max Geometric Mean Inefficiency: {:.4f}".format(np.max(geometric_inefficiencies)))
    
    return {
        'mae': mae.item() if isinstance(mae, torch.Tensor) else mae,
        'rmse': rmse.item() if isinstance(rmse, torch.Tensor) else rmse,
        'mape': mape.item() if isinstance(mape, torch.Tensor) else mape,
        'nll': nll.item(),
        'picp': picp.item(),
        'mpiw': mpiw.item(),
        'geo_mean_inefficiency': geo_mean_inefficiency,
        'geo_std_inefficiency': geo_std_inefficiency,
        'geo_min_inefficiency': np.min(geometric_inefficiencies),
        'geo_max_inefficiency': np.max(geometric_inefficiencies)
    }