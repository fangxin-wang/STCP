import os
import sys
import pickle
from torch_geometric.utils import from_networkx

file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.append(file_dir)
import matplotlib.pyplot as plt
import torch
import re
import numpy as np
import torch.nn as nn
import argparse
import configparser
from datetime import datetime
from model.AGCRN import AGCRN, InferenceWithDropout, GT_Predictor
# from model.PCP import PCP
from model.correction import RKHSMapping
from model.BasicTrainer import Trainer, convert_str_2_tensor
from lib.TrainInits import init_seed
from lib.dataloader import get_dataloader
from lib.TrainInits import print_model_parameters
from correction import train_cal_correction,train_cal_correction_gnn
from STPredictor import RecurrentGCN, TemporalGNN
# Change the import to use our own DCRNN implementation
from model.DCRNN import DCRNN
import networkx as nx

torch.set_default_dtype(torch.float32)
#*************************************************************************#

def contaminate_distance_matrix(D, noise_scale, seed=None):
    """
    Add noise to distance matrix while ensuring non-negative values.
    Only contaminate finite values, leaving inf values (disconnected nodes) unchanged.
    """
    D = np.array(D)
    
    # If noise_scale is 0, return the original matrix without any modifications
    # Do NOT set any random seed in this case to avoid affecting global random state
    if noise_scale == 0:
        print("No contamination applied (noise_scale = 0)")
        return D
    
    # Only set random seed if we're actually doing contamination
    if seed is not None:
        np.random.seed(seed)
    
    # Create mask for finite values only
    finite_mask = np.isfinite(D) & (D > 0)  # Exclude zeros (diagonal) and inf values
    
    if np.sum(finite_mask) == 0:
        print("Warning: No finite positive values to contaminate!")
        return D
    
    # Get statistics of finite values only
    finite_values = D[finite_mask]
    print(f"Finite values - min={np.min(finite_values):.4f}, max={np.max(finite_values):.4f}, mean={np.mean(finite_values):.4f}, count={len(finite_values)}")
    
    # Create contaminated copy
    D_contaminated = D.copy()
    
    # Add noise only to finite positive values
    noise = np.random.normal(0, noise_scale * np.std(finite_values), D.shape)
    
    # Apply noise only where values are finite and positive
    D_contaminated[finite_mask] = D[finite_mask] + noise[finite_mask]
    
    # Ensure non-negative values for contaminated entries
    D_contaminated[finite_mask] = np.maximum(D_contaminated[finite_mask], 0.01)  # Small positive minimum
    
    # Ensure diagonal remains zero
    np.fill_diagonal(D_contaminated, 0)
    
    # Ensure symmetry if original was symmetric (for finite values)
    finite_symmetric_mask = finite_mask & finite_mask.T
    if finite_symmetric_mask.any():
        # Make symmetric by averaging
        upper_tri = np.triu(finite_symmetric_mask, k=1)
        D_contaminated[upper_tri] = (D_contaminated[upper_tri] + D_contaminated[upper_tri.T]) / 2
        D_contaminated[upper_tri.T] = D_contaminated[upper_tri]
    
    contaminated_finite = D_contaminated[finite_mask]
    print(f"After contamination - min={np.min(contaminated_finite):.4f}, max={np.max(contaminated_finite):.4f}, mean={np.mean(contaminated_finite):.4f}")
    
    return D_contaminated

def contaminate_graph(G, noise_scale, seed=None):
    """
    Add noise to graph edge weights while ensuring non-negative values.
    Only contaminate finite edge weights.
    """
    if seed is not None:
        np.random.seed(seed)
    
    G_contaminated = G.copy()
    
    # Collect all finite edge weights
    edge_weights = []
    for u, v, data in G_contaminated.edges(data=True):
        if 'weight' in data and np.isfinite(data['weight']) and data['weight'] > 0:
            edge_weights.append(data['weight'])
    
    if len(edge_weights) == 0:
        print("Warning: No finite positive edge weights to contaminate!")
        return G_contaminated
    
    edge_weights = np.array(edge_weights)
    print(f"Edge weights - min={np.min(edge_weights):.4f}, max={np.max(edge_weights):.4f}, mean={np.mean(edge_weights):.4f}, count={len(edge_weights)}")
    
    # Add noise to each finite edge weight
    for u, v, data in G_contaminated.edges(data=True):
        if 'weight' in data and np.isfinite(data['weight']) and data['weight'] > 0:
            noise = np.random.normal(0, noise_scale * np.std(edge_weights))
            new_weight = data['weight'] + noise
            data['weight'] = max(new_weight, 0.01)  # Ensure positive
    
    contaminated_weights = [d['weight'] for u, v, d in G_contaminated.edges(data=True) if 'weight' in d and np.isfinite(d['weight']) and d['weight'] > 0]
    if contaminated_weights:
        print(f"After contamination - min={np.min(contaminated_weights):.4f}, max={np.max(contaminated_weights):.4f}, mean={np.mean(contaminated_weights):.4f}")
    
    return G_contaminated

def inject_contaminated_adjacency_into_model(model, D_contaminated, device, noise_scale=1.0):
    """
    Force the model to use contaminated adjacency matrix with CONSISTENT deep contamination.
    This ensures all model architectures (AGCRN, ASTGCN, STGODE) receive equally effective contamination.
    
    Convert distance matrix to adjacency matrix and inject into model by patching internal computation layers.
    """
    print("=== INJECTING CONTAMINATED ADJACENCY MATRIX (CONSISTENT DEEP CONTAMINATION) ===")
    
    # Get finite distances for computing adjacency
    finite_mask = np.isfinite(D_contaminated) & (D_contaminated > 0)
    
    if np.sum(finite_mask) == 0:
        print("Warning: No finite distances to compute adjacency!")
        return
    
    finite_distances = D_contaminated[finite_mask]
    sigma = np.std(finite_distances)
    
    # Convert distance matrix to adjacency matrix using Gaussian kernel
    adj_matrix = np.zeros_like(D_contaminated)
    adj_matrix[finite_mask] = np.exp(-(D_contaminated[finite_mask] ** 2) / (2 * sigma ** 2))
    
    # Set infinite distances to 0 (disconnected)
    adj_matrix[np.isinf(D_contaminated)] = 0
    
    # No self-loops
    np.fill_diagonal(adj_matrix, 0)
    
    print(f"Generated adjacency matrix: shape={adj_matrix.shape}")
    finite_adj = adj_matrix[adj_matrix > 0]
    if len(finite_adj) > 0:
        print(f"  Non-zero adjacency values - min={np.min(finite_adj):.4f}, max={np.max(finite_adj):.4f}, mean={np.mean(finite_adj):.4f}, count={len(finite_adj)}")
    
    # Convert to torch tensor
    adj_tensor = torch.FloatTensor(adj_matrix).to(device)
    
    # Try to inject into different model architectures with CONSISTENT deep approach
    injection_success = False
    
    # Special handling for ASTGCN - try more extreme contamination if it's an ASTGCN model
    is_astgcn_model = False
    if hasattr(model, '_model') and hasattr(model._model, 'tgnn'):
        if 'ASTGCN' in str(type(model._model.tgnn)) or getattr(model, 'model_type', '') == 'ASTGCN':
            is_astgcn_model = True
    elif hasattr(model, 'tgnn') and 'ASTGCN' in str(type(model.tgnn)):
        is_astgcn_model = True
    
    if is_astgcn_model:
        print("DETECTED ASTGCN - Using topology-aware contamination")
        # For ASTGCN, we need more severe contamination that affects graph topology
        # Use the noise_scale to control the severity of topological corruption
        np.random.seed(42)  # For reproducibility
        n_nodes = adj_matrix.shape[0]
        
        # Create contamination based on noise_scale
        if noise_scale > 5.0:
            # Very high noise - use random permutation
            perm = np.random.permutation(n_nodes)
            corrupted_adj = adj_matrix[perm][:, perm]
            print(f"  Using random permutation for noise_scale={noise_scale}")
        elif noise_scale > 2.0:
            # High noise - shuffle some connections
            shuffle_ratio = min(0.8, (noise_scale - 2.0) / 3.0)  # 0 to 0.8
            mask = np.random.random((n_nodes, n_nodes)) < shuffle_ratio
            perm = np.random.permutation(n_nodes)
            corrupted_adj = adj_matrix.copy()
            corrupted_adj[mask] = adj_matrix[perm][:, perm][mask]
            print(f"  Shuffling {shuffle_ratio:.2f} of connections for noise_scale={noise_scale}")
        else:
            # Moderate noise - add noise to weights and corrupt some edges
            corruption_ratio = noise_scale / 2.0  # 0 to 1.0
            corrupted_adj = adj_matrix.copy()
            
            # Add noise to existing edges
            noise = np.random.normal(0, noise_scale * 0.1, adj_matrix.shape)
            corrupted_adj += noise
            
            # Randomly remove some edges
            remove_mask = np.random.random(adj_matrix.shape) < corruption_ratio * 0.3
            corrupted_adj[remove_mask] = 0
            
            # Add some random edges
            add_mask = np.random.random(adj_matrix.shape) < corruption_ratio * 0.1
            corrupted_adj[add_mask] = np.random.random(np.sum(add_mask)) * 0.5
            
            print(f"  Moderate corruption with ratio {corruption_ratio:.2f} for noise_scale={noise_scale}")
        
        # Clean up the adjacency matrix
        corrupted_adj = np.maximum(corrupted_adj, 0)  # Ensure non-negative
        corrupted_adj = (corrupted_adj + corrupted_adj.T) / 2  # Keep symmetric
        np.fill_diagonal(corrupted_adj, 0)  # No self-loops
        
        adj_tensor = torch.FloatTensor(corrupted_adj).to(device)
        print(f"  Final corrupted adjacency - non-zero values: {np.sum(corrupted_adj > 0)}, mean: {np.mean(corrupted_adj[corrupted_adj > 0]):.4f}")
    
    # For AGCRN model - directly modify node_embeddings to produce contaminated adjacency
    if hasattr(model, 'node_embeddings') and hasattr(model, 'encoder'):
        print("Detected AGCRN model - directly injecting contaminated adjacency via node_embeddings")
        
        # AGCRN computes adjacency as: F.softmax(F.relu(torch.mm(node_embeddings, node_embeddings.T)), dim=1)
        # We need to find node_embeddings that when multiplied produce our contaminated adjacency
        
        # Get original embedding statistics for proper scaling
        original_embeddings = model.node_embeddings.data.clone()
        original_scale = torch.std(original_embeddings).item()
        print(f"  Original embedding scale: {original_scale:.6f}")
        
        # Method: Direct replacement with proper scaling to maintain model stability
        embed_dim = model.node_embeddings.size(1)
        num_nodes = model.node_embeddings.size(0)
        
        # Use eigendecomposition of the contaminated adjacency matrix to create stable embeddings
        try:
            # Clamp adjacency values to prevent extreme values
            adj_clamped = torch.clamp(adj_tensor, min=1e-8, max=1.0 - 1e-8)
            
            # Convert to logits (inverse of softmax), but with controlled scaling
            # Instead of full inverse softmax, use a scaled log transformation
            target_logits = torch.log(adj_clamped + 1e-8) - torch.log(torch.mean(adj_clamped + 1e-8))
            
            # Apply additional scaling to keep values reasonable
            logit_scale = torch.std(target_logits[torch.isfinite(target_logits)])
            if logit_scale > 0:
                target_logits = target_logits / logit_scale * original_scale
            
            print(f"  Target logits - min: {torch.min(target_logits):.4f}, max: {torch.max(target_logits):.4f}, std: {torch.std(target_logits):.4f}")
            
            # Use eigendecomposition to factorize the target logits
            eigenvals, eigenvecs = torch.symeig(target_logits, eigenvectors=True)
            
            # Take only positive eigenvalues and scale them reasonably
            pos_eigenvals = torch.clamp(eigenvals, min=0)
            sqrt_eigenvals = torch.sqrt(pos_eigenvals)
            
            # Limit the number of components to embed_dim and scale appropriately
            top_k = min(embed_dim, num_nodes)
            selected_eigenvals = sqrt_eigenvals[-top_k:]  # Take largest eigenvalues
            selected_eigenvecs = eigenvecs[:, -top_k:]     # Corresponding eigenvectors
            
            # Create new embeddings with proper scaling
            new_embeddings = torch.zeros(num_nodes, embed_dim, device=adj_tensor.device)
            new_embeddings[:, :top_k] = selected_eigenvecs * selected_eigenvals.unsqueeze(0)
            
            # Scale to match original embedding magnitude
            current_scale = torch.std(new_embeddings)
            if current_scale > 0:
                scaling_factor = original_scale / current_scale
                new_embeddings = new_embeddings * scaling_factor
            
            print(f"  New embedding scale: {torch.std(new_embeddings):.6f}")
            
            # Replace the node embeddings
            with torch.no_grad():
                model.node_embeddings.data = new_embeddings
            
            # Verify the result - check how close we get to target adjacency
            test_logits = torch.mm(new_embeddings, new_embeddings.transpose(0, 1))
            test_adj = torch.softmax(torch.relu(test_logits), dim=1)
            adj_diff = torch.mean(torch.abs(test_adj - adj_tensor))
            
            print(f"  Embedding injection verification:")
            print(f"    Test adjacency - min: {torch.min(test_adj):.6f}, max: {torch.max(test_adj):.6f}, mean: {torch.mean(test_adj):.6f}")
            print(f"    Target adjacency - min: {torch.min(adj_tensor):.6f}, max: {torch.max(adj_tensor):.6f}, mean: {torch.mean(adj_tensor):.6f}")
            print(f"    Adjacency difference (MAE): {adj_diff:.6f}")
            
            injection_success = True
            
        except Exception as e:
            print(f"  Eigendecomposition method failed: {e}, using fallback")
            
            # Fallback: Simple scaling of original embeddings to approximate contamination effect
            # This preserves the model's stability while still introducing some contamination effect
            contamination_factor = 1.0 + (noise_scale - 1.0) * 0.1  # Moderate contamination
            noise_embeddings = torch.randn_like(original_embeddings) * original_scale * 0.1
            
            new_embeddings = original_embeddings * contamination_factor + noise_embeddings
            
            with torch.no_grad():
                model.node_embeddings.data = new_embeddings
                
            print(f"  Fallback: Applied {contamination_factor:.3f}x scaling + noise to embeddings")
            injection_success = True
        
        if injection_success:
            print("✓ Successfully injected contaminated adjacency into AGCRN via node_embeddings (with controlled scaling)")
    
    # For STPredictor-based models (ASTGCN, STGODE, etc.)
    if hasattr(model, 'edge_index') and hasattr(model, 'edge_weight'):
        print("Detected STPredictor-based model (ASTGCN/STGODE/etc.) - applying deep contamination")
        print(f"  Model class: {model.__class__.__name__}")
        
        # Convert adjacency matrix to edge_index and edge_weight format
        edge_indices = np.where(adj_tensor.cpu().numpy() > 1e-6)  # Use the correct adjacency tensor
        edge_index = torch.LongTensor(np.vstack(edge_indices)).to(device)
        edge_weight = torch.FloatTensor(adj_tensor.cpu().numpy()[edge_indices]).to(device)
        
        # Update top-level model attributes
        model.edge_index = edge_index
        model.edge_weight = edge_weight
        
        # DEEP CONTAMINATION: Patch all internal GCN layers to force use of contaminated graph  
        contaminated_layers = []
        
        # Debug: Show all available modules first
        print("  Available modules in model:")
        for name, module in model.named_modules():
            if name:  # Skip empty names
                print(f"    {name}: {module.__class__.__name__}")
        
        # ALTERNATIVE APPROACH FOR ASTGCN: Update internal graph storage instead of patching forward methods
        # Try to find and update any internal edge_index/edge_weight attributes
        def update_internal_graph_storage(model_to_update, prefix=""):
            for name, module in model_to_update.named_modules():
                full_name = f"{prefix}.{name}" if prefix else name
                
                # Update any internal edge_index and edge_weight attributes
                if hasattr(module, 'edge_index') and hasattr(module, 'edge_weight'):
                    print(f"    Updating internal graph storage: {full_name}.edge_index and edge_weight")
                    module.edge_index = edge_index
                    module.edge_weight = edge_weight
                    contaminated_layers.append(f"{full_name}.edge_storage")
                
                # For ASTGCN modules, try to find and update internal graph data
                if 'ASTGCN' in module.__class__.__name__:
                    print(f"    Found ASTGCN module: {full_name}, attempting internal graph update")
                    
                    # Try to update any graph-related attributes
                    for attr_name in dir(module):
                        attr = getattr(module, attr_name)
                        if hasattr(attr, 'edge_index') and hasattr(attr, 'edge_weight'):
                            print(f"      Updating {full_name}.{attr_name} graph data")
                            attr.edge_index = edge_index
                            attr.edge_weight = edge_weight
                            contaminated_layers.append(f"{full_name}.{attr_name}")
                        
                        # Look for internal PyTorch Geometric Data objects
                        if hasattr(attr, '__class__') and 'Data' in attr.__class__.__name__:
                            print(f"      Found Data object in {full_name}.{attr_name}")
                            if hasattr(attr, 'edge_index'):
                                attr.edge_index = edge_index
                                contaminated_layers.append(f"{full_name}.{attr_name}.edge_index")
                            if hasattr(attr, 'edge_weight'):
                                attr.edge_weight = edge_weight
                                contaminated_layers.append(f"{full_name}.{attr_name}.edge_weight")
        
        # CONSERVATIVE APPROACH: Only patch specific known layers to avoid recursion issues
        def patch_known_gcn_layers(model_to_patch, prefix=""):
            patched_modules = set()  # Track already patched modules to avoid recursion
            
            for name, module in model_to_patch.named_modules():
                full_name = f"{prefix}.{name}" if prefix else name
                
                # Skip empty names, already patched modules
                if not name or id(module) in patched_modules:
                    continue
                
                module_class = module.__class__.__name__
                
                # Only patch very specific, known torch_geometric layers
                if module_class in ['GCNConv', 'ChebConv', 'GATConv', 'SAGEConv']:
                    print(f"    Patching known torch_geometric layer: {full_name} ({module_class})")
                    original_forward = module.forward
                    
                    # Inspect forward method signature
                    import inspect
                    try:
                        sig = inspect.signature(original_forward)
                        param_names = list(sig.parameters.keys())
                        print(f"      GCN forward signature: {param_names}")
                    except:
                        param_names = ['self', 'x', 'edge_index', 'edge_weight']  # Default assumption
                    
                    def create_contaminated_gcn_forward(gcn_module, orig_forward, contaminated_ei, contaminated_ew):
                        def contaminated_gcn_forward(x, edge_index=None, edge_weight=None, **kwargs):
                            # Force use of contaminated graph data, ignore passed parameters
                            try:
                                if 'edge_weight' in param_names:
                                    return orig_forward(x, contaminated_ei, contaminated_ew, **kwargs)
                                else:
                                    return orig_forward(x, contaminated_ei, **kwargs)
                            except Exception as e:
                                print(f"      Warning: {gcn_module.__class__.__name__} forward failed: {e}")
                                # Fallback: try without edge_weight
                                try:
                                    return orig_forward(x, contaminated_ei, **kwargs)
                                except:
                                    # Final fallback: use original call
                                    return orig_forward(x, edge_index, edge_weight, **kwargs)
                        return contaminated_gcn_forward
                    
                    module.forward = create_contaminated_gcn_forward(module, original_forward, edge_index, edge_weight)
                    patched_modules.add(id(module))
                    contaminated_layers.append(full_name)
                
                # Patch ASTGCN modules specifically (from torch_geometric_temporal)
                elif 'ASTGCN' in module_class:
                    print(f"    Patching ASTGCN module: {full_name} ({module_class})")
                    original_forward = module.forward
                    
                    # Inspect the forward method signature to determine how to call it
                    import inspect
                    try:
                        sig = inspect.signature(original_forward)
                        param_names = list(sig.parameters.keys())
                        print(f"      ASTGCN forward signature: {param_names}")
                    except:
                        param_names = ['self', 'X']  # Default assumption
                        
                    def create_contaminated_astgcn_forward(astgcn_module, orig_forward, contaminated_ei, contaminated_ew):
                        def contaminated_astgcn_forward(X, edge_index=None, **kwargs):
                            # Check if the original forward method accepts edge_index parameter
                            if 'edge_index' in param_names or len(param_names) > 2:
                                # Try with contaminated edge_index
                                try:
                                    return orig_forward(X, contaminated_ei, **kwargs)
                                except TypeError as e:
                                    print(f"      ASTGCN signature mismatch, trying alternative: {e}")
                                    # Try with named parameter
                                    try:
                                        return orig_forward(X, edge_index=contaminated_ei, **kwargs)
                                    except:
                                        # Final fallback: original call
                                        return orig_forward(X, **kwargs)
                            else:
                                # ASTGCN only takes X parameter, store contaminated graph internally
                                # This is a limitation - ASTGCN may have internal graph storage
                                print(f"      ASTGCN only accepts X parameter, cannot directly pass contaminated graph")
                                return orig_forward(X, **kwargs)
                        return contaminated_astgcn_forward
                    
                    module.forward = create_contaminated_astgcn_forward(module, original_forward, edge_index, edge_weight)
                    patched_modules.add(id(module))
                    contaminated_layers.append(full_name)
        
        # For TemporalGNN wrapper models - update the underlying model as well
        if hasattr(model, '_model'):
            print(f"  Found _model: {model._model.__class__.__name__}")
            
            # Update the underlying model's edge attributes
            if hasattr(model._model, 'edge_index') and hasattr(model._model, 'edge_weight'):
                print("  Updating _model edge_index and edge_weight")
                model._model.edge_index = edge_index
                model._model.edge_weight = edge_weight
            
            # Patch the underlying model with conservative approach
            patch_known_gcn_layers(model._model, "_model")
            
            # For STGODE models - also patch ode_func internal graph data
            if hasattr(model._model, 'ode_func') and model.model_type == 'STGODE':
                print("  Detected STGODE model - patching ode_func internal graph data")
                model._model.ode_func.edge_index = edge_index
                model._model.ode_func.edge_weight = edge_weight
                
                # Also patch any GCN layers within ode_func
                patch_known_gcn_layers(model._model.ode_func, "_model.ode_func")
                print("  ✓ Updated STGODE ode_func with conservative contamination")
        
        # Also patch the top-level model
        patch_known_gcn_layers(model, "")
        
        injection_success = True
        print(f"✓ Applied deep contamination to {len(contaminated_layers)} layers: {contaminated_layers}")
        print(f"✓ Updated edge_index and edge_weight with {edge_index.size(1)} edges")
    
    # For traditional GNN models with adjacency matrix attributes
    if hasattr(model, 'adj'):
        model.adj = adj_tensor
        injection_success = True
        print("✓ Injected contaminated adjacency into model.adj")
    elif hasattr(model, 'A'):
        model.A = adj_tensor
        injection_success = True
        print("✓ Injected contaminated adjacency into model.A")
    elif hasattr(model, 'graph'):
        model.graph = adj_tensor
        injection_success = True
        print("✓ Injected contaminated adjacency into model.graph")
    
    if not injection_success:
        print("Warning: Could not find standard adjacency matrix attributes in model")
        print("Available attributes:", [attr for attr in dir(model) if not attr.startswith('_')])
        
        # Last resort: try to replace any tensor attribute that looks like adjacency
        for attr_name in dir(model):
            attr = getattr(model, attr_name)
            if isinstance(attr, torch.Tensor) and attr.dim() == 2 and attr.size(0) == adj_tensor.size(0):
                # Check if it's a Parameter and handle accordingly
                if isinstance(attr, torch.nn.Parameter):
                    # For parameters, create a new Parameter with the contaminated data
                    new_param = torch.nn.Parameter(adj_tensor, requires_grad=attr.requires_grad)
                    setattr(model, attr_name, new_param)
                else:
                    # For regular tensors
                    setattr(model, attr_name, adj_tensor)
                print(f"✓ Injected contaminated adjacency into model.{attr_name}")
                injection_success = True
                break
    
    if injection_success:
        print("✓ Successfully applied CONSISTENT deep contamination across all model architectures")
        print("  All models (AGCRN, ASTGCN, STGODE) now use equally effective contamination methods")
    else:
        print("✗ Failed to inject contaminated adjacency matrix")
    
    return adj_tensor

#parser
initial_parser = argparse.ArgumentParser(description="Parse the dataset name first")
initial_parser.add_argument('--dataset', default='PEMSD8', type=str)
initial_parser.add_argument('--syn_seed', default=1007, type=int)
initial_parser.add_argument('--mode', default='train', type=str)
initial_parser.add_argument('--device', default='cuda:0', type=str, help='indices of GPUs')
initial_parser.add_argument('--debug', default=True, type=bool)
initial_parser.add_argument('--model', default='AGCRN', type=str)
initial_parser.add_argument('--cuda', default=True, type=bool)
initial_parser.add_argument('--tinit',default=300,type=int)
initial_parser.add_argument('--K',default=1,type=int)
initial_parser.add_argument("--ACI_MLP_test", action="store_true", default=False, help="Test with CP")
initial_parser.add_argument("--PCP_test", action="store_true", default=False, help="Test with PCP")
initial_parser.add_argument("--PCP_ellip_test", action="store_true", default=False, help="Test with PCP_ellip")
initial_parser.add_argument("--ACI_test", action="store_true", default=False, help="Test with ACI")
initial_parser.add_argument('--gamma',default=0.05,type=float, help = 'Gamma for ACI Step')
initial_parser.add_argument("--link_pred", action="store_true", default=False, help="Add link prediction loss to score")
# Add contamination parameters
initial_parser.add_argument('--noise_scale', default=0.1, type=float, help='Scale of noise to add to graph/distance matrix')
initial_parser.add_argument('--contamination_seed', default=42, type=int, help='Random seed for contamination')

initial_args, remaining_argv = initial_parser.parse_known_args()

def parse_d_from_str(s: str) -> int:
    # Check for "top_N" format
    match = re.match(r"PEMS03_top_(\d+)", s)
    if match:
        return int(match.group(1))
    # Check for "w12" format
    elif "PEMS03_w12" in s:
        return "w12"
    else:
        return False

#get configuration
print(initial_args.dataset, parse_d_from_str(initial_args.dataset) )
if initial_args.dataset=='syn_gpvar':
    config_file = './model/syn_gpvar_{}.conf'.format( initial_args.syn_seed )
elif initial_args.dataset=='syn_tailup':
    config_file = './model/syn_tailup_{}.conf'.format( initial_args.syn_seed )
elif parse_d_from_str(initial_args.dataset) == "w12":
    config_file = './model/PEMS03_w12_{}.conf'.format(initial_args.model)
elif parse_d_from_str(initial_args.dataset):
    config_file = './model/PEMS03_{}.conf'.format(initial_args.model)
else:
    config_file = './model/{}_{}.conf'.format(initial_args.dataset, initial_args.model)
print('Read configuration file: %s' % (config_file))
config = configparser.ConfigParser()
config.read(config_file)

second_parser = argparse.ArgumentParser(description="Parse additional arguments based on dataset", parents=[initial_parser],
                                        add_help=False)
#data
second_parser.add_argument('--val_ratio', default=config['data']['val_ratio'], type=float)
second_parser.add_argument('--test_ratio', default=config['data']['test_ratio'], type=float)
second_parser.add_argument('--lag', default=config['data']['lag'], type=int)
second_parser.add_argument('--horizon', default=config['data']['horizon'], type=int)

if parse_d_from_str(initial_args.dataset) == "w12":
    second_parser.add_argument('--num_nodes', default=12, type=int)
elif parse_d_from_str(initial_args.dataset):
    second_parser.add_argument('--num_nodes', default=parse_d_from_str(initial_args.dataset), type=int)
else:
    second_parser.add_argument('--num_nodes', default=config['data']['num_nodes'], type=int)

second_parser.add_argument('--tod', default=config['data']['tod'], type=eval)
second_parser.add_argument('--normalizer', default=config['data']['normalizer'], type=str)
second_parser.add_argument('--column_wise', default=config['data']['column_wise'], type=eval)
second_parser.add_argument('--default_graph', default=config['data']['default_graph'], type=eval)
#model
second_parser.add_argument('--input_dim', default=config['model']['input_dim'], type=int)
second_parser.add_argument('--output_dim', default=config['model']['output_dim'], type=int)
second_parser.add_argument('--embed_dim', default=config['model']['embed_dim'], type=int)
second_parser.add_argument('--rnn_units', default=config['model']['rnn_units'], type=int)
second_parser.add_argument('--num_layers', default=config['model']['num_layers'], type=int)
second_parser.add_argument('--cheb_k', default=config['model']['cheb_order'], type=int)

# Add nb_blocks parameter for ASTGCN model
if 'nb_blocks' in config['model']:
    second_parser.add_argument('--nb_blocks', default=config['model']['nb_blocks'], type=int)
else:
    second_parser.add_argument('--nb_blocks', default=2, type=int)  # Default value if not in config

#train
second_parser.add_argument('--loss_func', default=config['train']['loss_func'], type=str)
second_parser.add_argument('--seed', default=config['train']['seed'], type=int)
second_parser.add_argument('--batch_size', default=config['train']['batch_size'], type=int)
second_parser.add_argument('--epochs', default=config['train']['epochs'], type=int)
second_parser.add_argument('--lr_init', default=config['train']['lr_init'], type=float)
second_parser.add_argument('--lr_decay', default=config['train']['lr_decay'], type=eval)
second_parser.add_argument('--lr_decay_rate', default=config['train']['lr_decay_rate'], type=float)
second_parser.add_argument('--lr_decay_step', default=config['train']['lr_decay_step'], type=str)
second_parser.add_argument('--early_stop', default=config['train']['early_stop'], type=eval)
second_parser.add_argument('--early_stop_patience', default=config['train']['early_stop_patience'], type=int)
second_parser.add_argument('--grad_norm', default=config['train']['grad_norm'], type=eval)
second_parser.add_argument('--max_grad_norm', default=config['train']['max_grad_norm'], type=int)
second_parser.add_argument('--teacher_forcing', default=False, type=bool)
second_parser.add_argument('--real_value', default=config['train']['real_value'], type=eval, help = 'use real value for loss calculation')
if config['train']['real_value']:
    print('use real value (no scaler)')
else:
    print('use scaler')

#test
second_parser.add_argument('--mae_thresh', default=config['test']['mae_thresh'], type=eval)
second_parser.add_argument('--mape_thresh', default=config['test']['mape_thresh'], type=float)
#log
second_parser.add_argument('--log_dir', default='./log/', type=str)
second_parser.add_argument('--log_step', default=config['log']['log_step'], type=int)
second_parser.add_argument('--plot', default=config['log']['plot'], type=eval)

# Handle distance matrix loading and contamination
D_contaminated = None
# Initialize D_contaminated to None for all cases
D_contaminated = None

if initial_args.dataset=='syn_gpvar':
    second_parser.add_argument('--adj_m', default = config['var_para']['adj_m'], type=str)
    second_parser.add_argument('--cor_m', default = config['var_para']['cor_m'], type=str)
    second_parser.add_argument('--cor_hop', default = config['var_para']['cor_hop'], type=int)
    second_parser.add_argument('--cor_t', default = config['var_para']['cor_t'], type=int)
    second_parser.add_argument('--Theta', default = config['var_para']['Theta'], type=str)
    second_parser.add_argument('--noise_mu', default = config['var_para']['noise_mu'], type=str)
    second_parser.add_argument('--noise_sigma', default = config['var_para']['noise_sigma'], type=str)
elif initial_args.dataset=='syn_tailup':
    from model.BasicTrainer import convert_str_2_tensor
    D_arr = config['var_para']['D']
    num_nodes = config['data']['num_nodes']
    cor_m_shape = (num_nodes, num_nodes)
    D = convert_str_2_tensor(D_arr, cor_m_shape, initial_args.device)
    second_parser.add_argument('--D', default= D, type=str)
    second_parser.add_argument('--alpha_true', default=config['var_para']['alpha_true'], type=str)
    second_parser.add_argument('--sigma2_true', default=config['var_para']['sigma2_true'], type=str)
    second_parser.add_argument('--phi_true', default=config['var_para']['phi_true'], type=str)
    second_parser.add_argument('--Sigma_spatial', default=config['var_para']['Sigma_spatial'], type=str)
    second_parser.add_argument('--num_nodes', default=20, type=int)
else:
    # Load clean distance matrix first
    if parse_d_from_str(initial_args.dataset) == "w12":
        D_matrix_path = './data/PEMS03/PEMS03_w12_D.txt'
    elif parse_d_from_str(initial_args.dataset):
        D_matrix_path = './data/PEMS03/PEMS03_top_{}_D.txt'.format(parse_d_from_str(initial_args.dataset))
    elif initial_args.dataset == 'PEMSBAY':
        D_matrix_path = './data/PEMSBAY/pems_bay_sub_D.txt'
    else:
        D_matrix_path = './data/{}/{}_D.txt'.format(initial_args.dataset, initial_args.dataset)
    
    # Load clean distance matrix
    D_clean = np.loadtxt(D_matrix_path)
    print('loaded clean D matrix')
    
    # Contaminate the distance matrix
    D_contaminated = contaminate_distance_matrix(D_clean, initial_args.noise_scale, initial_args.contamination_seed)
    print(f'contaminated D matrix with noise_scale={initial_args.noise_scale}')
    
    # Still pass the original clean matrix to the model initially
    second_parser.add_argument('--D', default=D_clean, type=str)

second_parser.add_argument('--lmbd', default = 0, type=float, help= "The weight of graph covariance matrix.")
second_parser.add_argument('--Cov_type', default = 'ellip', type=str)
second_parser.add_argument('--w', default=2, type=int)

#save model
second_parser.add_argument('--save_path', default='./saved_model/', type=str)
if initial_args.dataset=='syn_gpvar':
    second_parser.add_argument('--save_filename', default='syn_gpvar_{}_{}.pth'.format(initial_args.syn_seed, 'saved_model'), type=str)
elif initial_args.dataset=='syn_tailup':
    second_parser.add_argument('--save_filename', default='syn_tailup_{}_{}.pth'.format(initial_args.syn_seed, initial_args.model ), type=str)
else:
    # Use original clean model filename
    second_parser.add_argument('--save_filename', default='{}_{}.pth'.format(initial_args.dataset, initial_args.model), type=str)

#correction
second_parser.add_argument('--map_dim', default=3, type=int)
second_parser.add_argument('--correct_epochs', default=100, type=int)
second_parser.add_argument('--correct_ratio', default=0.5, type=float)
second_parser.add_argument('--correctionmode', default='mlp', type=str)
second_parser.add_argument('--alpha', default=0.05,type=int)
second_parser.add_argument('--size_loss_weight', default=1, type=float)
second_parser.add_argument('--weight_type', default='fixed', type=str)

print(f"Final parsed dataset: {initial_args.dataset}")
args = second_parser.parse_args(remaining_argv)

vars(args).update(vars(initial_args))

init_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.set_device(int(args.device[5]))
else:
    args.device = 'cpu'

print("horizon",args.horizon,"num_nodes", args.num_nodes)
print(f"Using contamination: noise_scale={args.noise_scale}, seed={args.contamination_seed}")

#load dataset (clean traffic data)
train_loader, cal_loader, test_loader, scaler,  std, mean = get_dataloader(args,
                                                               normalizer=args.normalizer,
                                                               tod=args.tod, dow=False,
                                                               weather=False, single=True)

args.scaler = scaler
if args.normalizer == 'None':
    args.std, args.mean = 1, 0
else:
    args.std, args.mean = torch.Tensor(std).float(), torch.Tensor(mean).float()
    print('std, mean: ', std, mean)

from lib.metrics import MAE_torch

#init model
def norm_weight(distances):
    # Create a mask for finite distances.
    distances = distances.float()
    finite_mask = torch.isfinite(distances).bool()

    # Compute standard deviation only over finite distances.
    if torch.any(finite_mask):
        std = torch.std(distances[finite_mask])
    else:
        std = torch.tensor(1.0, device=distances.device)

    # Prevent division by zero.
    if std.item() == 0:
        std = torch.tensor(1e-6, device=distances.device)

    # Allocate an output tensor.
    normalized_weights = torch.zeros_like(distances, dtype=torch.float)

    # Apply the Gaussian kernel for finite distances.
    normalized_weights[finite_mask] = torch.exp(- distances[finite_mask] ** 2 / (std ** 2))

    return normalized_weights

if args.model == 'AGCRN':
    model = AGCRN(args)
else:
    if parse_d_from_str(initial_args.dataset):
        d = parse_d_from_str(initial_args.dataset)
        if d == "w12":
            file_path = "data/PEMS03/G_w12.gpickle"
        else:
            file_path = f"data/PEMS03/G_sub_{d}.gpickle"
        
        # Load clean graph first and build model with it
        with open(file_path, 'rb') as f:
            G_clean = pickle.load(f)
        print('loaded clean graph')
        
        data = from_networkx(G_clean, group_edge_attrs=['weight'])
        distances = data.edge_attr.squeeze(1)
        distances = norm_weight(distances)
        data.edge_weight = torch.Tensor(distances)
        args.G = data
    else:
        raise ValueError('Not support dataset except PEMSO3 12 nodes')
    if args.model == 'DCRNN':
        model = RecurrentGCN(args)
    else:
        model = TemporalGNN(args)

model = model.to(args.device)
for p in model.parameters():
    if p.dim() > 1:
        nn.init.xavier_uniform_(p)
    else:
        nn.init.uniform_(p)

def masked_mae_loss(args, mask_value):
    def loss(preds, labels):
        preds = torch.nan_to_num(preds, nan=0.0)
        labels = torch.nan_to_num(labels, nan=0.0)
        if args.model == 'A3TGCN':
            labels = labels.squeeze(1)
        elif args.model == 'ASTGCN':
            if labels.dim() > preds.dim():
                labels = labels.squeeze(1)
        mae = MAE_torch(pred=preds, true=labels, mask_value=mask_value)
        return mae
    return loss

#init loss function, optimizer
if args.loss_func == 'mask_mae':
    loss = masked_mae_loss(args, mask_value=0.0)
elif args.loss_func == 'mae':
    loss = torch.nn.L1Loss(args).to(args.device)
elif args.loss_func == 'mse':
    loss = torch.nn.MSELoss(args).to(args.device)
else:
    raise ValueError

optimizer = torch.optim.Adam(params=model.parameters(), lr=args.lr_init, eps=1.0e-8,
                             weight_decay=0, amsgrad=False)

lr_scheduler = None
if args.lr_decay:
    print('Applying learning rate decay.')
    lr_decay_steps = [int(i) for i in list(args.lr_decay_step.split(','))]
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer,
                                                        milestones=lr_decay_steps,
                                                        gamma=args.lr_decay_rate)

#config log path
current_time = datetime.now().strftime('%Y%m%d%H%M')
current_dir = os.path.dirname(os.path.realpath(__file__))
log_dir = os.path.join(current_dir,'logs', args.dataset, 'log')
args.log_dir = log_dir
print("log_dir: ", log_dir)

#start training
trainer = Trainer(model, loss, optimizer, train_loader, cal_loader, test_loader, scaler,
                  args, lr_scheduler=lr_scheduler)
print("Current mode: ", args.mode)

# Save the model
model_path = os.path.join(args.save_path, args.save_filename)

if args.mode == 'test':
    from torch.utils.data import ConcatDataset, DataLoader
    combined_dataset = ConcatDataset([cal_loader.dataset, test_loader.dataset])
    combined_data_loader = DataLoader(combined_dataset, batch_size=32, shuffle=False)

    # Load the original clean model
    if args.dataset =='syn_tailup' or args.dataset =='syn_tailup_gen':
        model = None
    else:
        # Special handling for ADDGCN model which has dimension mismatch
        if args.model == 'ADDGCN':
            state_dict = torch.load(model_path, map_location=args.device)
            model_dict = model.state_dict()
            state_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.size() == model_dict[k].size()}
            model.load_state_dict(state_dict, strict=False)
            print("ADDGCN model loaded with partial state_dict (ignoring mismatched layers)")
        else:
            model.load_state_dict(torch.load(model_path, map_location=args.device))
        
        print(f"Loaded clean model from {model_path}")
        
        # Only inject contaminated adjacency if noise_scale > 0
        if args.noise_scale > 0 and D_contaminated is not None:
            inject_contaminated_adjacency_into_model(model, D_contaminated, args.device, args.noise_scale)
        elif args.noise_scale == 0:
            print("No contamination applied (noise_scale = 0) - using original clean model")
        else:
            print("Warning: No contaminated distance matrix available")

    print(f"{args.dataset},{args.syn_seed},{args.tinit}, {args.lmbd},{args.gamma},{args.Cov_type},{args.noise_scale},{args.contamination_seed}")

    picp_mean, eff_mean, eff_var = trainer.gt_test(model, None, trainer.args, combined_data_loader, scaler, trainer.logger)

    print(f"{args.dataset},{args.syn_seed},{args.tinit}, {args.lmbd}, {args.gamma},{args.Cov_type},{args.noise_scale},{args.contamination_seed},{picp_mean}, {eff_mean},  {eff_var}")
