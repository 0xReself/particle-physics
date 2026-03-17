import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def visualize_features():
    csv_path = 'data/matched_events_all.csv'
    output_dir = 'plots'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Recalculate features manually since they are not saved in the CSV yet (dataset.py does it on the fly)
    # OR we can just use the same logic here
    print("Calculating features...")
    
    def get_p4(prefix):
        pt = df[f'{prefix}_pt'].values
        eta = df[f'{prefix}_eta'].values
        phi = df[f'{prefix}_phi'].values
        e = df[f'{prefix}_e'].values
        
        px = pt * np.cos(phi)
        py = pt * np.sin(phi)
        pz = pt * np.sinh(eta)
        return e, px, py, pz, eta, phi

    e1, px1, py1, pz1, eta1, phi1 = get_p4('vbf_q1_jet')
    e2, px2, py2, pz2, eta2, phi2 = get_p4('vbf_q2_jet')
    
    # Invariant Mass
    e_sum = e1 + e2
    px_sum = px1 + px2
    py_sum = py1 + py2
    pz_sum = pz1 + pz2
    
    m_sq = e_sum**2 - (px_sum**2 + py_sum**2 + pz_sum**2)
    df['vbf_jj_m'] = np.sqrt(np.maximum(m_sq, 0))
    
    # Delta Eta
    df['vbf_jj_deta'] = np.abs(eta1 - eta2)
    
    # Delta Phi
    dphi = np.abs(phi1 - phi2)
    df['vbf_jj_dphi'] = np.where(dphi > np.pi, 2*np.pi - dphi, dphi)
    
    features_to_plot = ['vbf_jj_m', 'vbf_jj_deta', 'vbf_jj_dphi']
    
    # Get unique CVV values
    cvv_values = sorted(df['cvv'].unique())
    print(f"CVV values found: {cvv_values}")
    
    for feature in features_to_plot:
        plt.figure(figsize=(10, 6))
        
        for cvv in cvv_values:
            subset = df[df['cvv'] == cvv]
            plt.hist(subset[feature], bins=50, alpha=0.5, label=f'cvv={cvv}', density=True, histtype='step', linewidth=2)
            
        plt.title(f'Distribution of {feature}')
        plt.xlabel(feature)
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        output_path = os.path.join(output_dir, f'{feature}_hist.png')
        plt.savefig(output_path)
        print(f"Saved {output_path}")
        plt.close()

if __name__ == "__main__":
    visualize_features()
