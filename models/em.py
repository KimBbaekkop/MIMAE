import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

def em_gaussian_impute(data, max_iter=100, tol=1e-4, verbose=False):

    X = data.copy()
    if isinstance(X, pd.DataFrame):
        columns = X.columns
        X = X.values
    else:
        columns = [f"x{i}" for i in range(X.shape[1])]

    n_samples, n_features = X.shape
    missing_mask = np.isnan(X)

    col_means = np.nanmean(X, axis=0)
    X[missing_mask] = np.take(col_means, np.where(missing_mask)[1])

    prev_log_likelihood = -np.inf
    best_log_likelihood = -np.inf
    best_X = None

    for iteration in range(max_iter):
        mu = np.mean(X, axis=0)
        sigma = np.cov(X, rowvar=False)

        for i in range(n_samples):
            obs_idx = ~missing_mask[i]
            miss_idx = missing_mask[i]
            if np.any(miss_idx):
                mu_obs = mu[obs_idx]
                mu_miss = mu[miss_idx]
                sigma_oo = sigma[np.ix_(obs_idx, obs_idx)]
                sigma_mo = sigma[np.ix_(miss_idx, obs_idx)]

                try:
                    sigma_oo_inv = np.linalg.inv(sigma_oo)
                except np.linalg.LinAlgError:
                    sigma_oo_inv = np.linalg.pinv(sigma_oo)

                x_obs = X[i, obs_idx]
                x_miss_est = mu_miss + sigma_mo @ sigma_oo_inv @ (x_obs - mu_obs)
                X[i, miss_idx] = x_miss_est

        try:
            sign, logdet = np.linalg.slogdet(sigma)
            if sign <= 0:
                log_likelihood = -np.inf
            else:
                centered = X - mu
                inv_sigma = np.linalg.pinv(sigma)
                log_likelihood = -0.5 * np.sum(centered @ inv_sigma * centered) - 0.5 * n_samples * (logdet + n_features * np.log(2 * np.pi))
        except:
            log_likelihood = -np.inf

        if log_likelihood > best_log_likelihood:
            best_log_likelihood = log_likelihood
            best_X = X.copy()
            print(f'BEST: {best_log_likelihood}')

        if verbose:
            print(f"Iter {iteration + 1}: log-likelihood = {log_likelihood:.6f}")

        if np.abs(log_likelihood - prev_log_likelihood) < tol:
            print("Converged.")
            break
        prev_log_likelihood = log_likelihood

    return pd.DataFrame(best_X, columns=columns)

numeric_columns = [
    'CDRSB', 'ADAS11', 'ADAS13', 'ADASQ4',
    'MMSE', 'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting',
    'RAVLT_perc_forgetting', 
    'LDELTOTAL', 
    'DIGITSCOR',
    'TRABSCOR', 'FAQ', 
    'MOCA', 
    'mPACCdigit', 'mPACCtrailsB'
]

npts = '16'
mr = 7
df = pd.read_csv(f'/data/data3/total_matched_adni_instances.csv').reset_index(drop=True)
scaler = StandardScaler()
scaler.fit(df[numeric_columns])
df[numeric_columns] = scaler.transform(df[numeric_columns])
imputed = em_gaussian_impute(df[numeric_columns])

imputed = pd.DataFrame(
    scaler.inverse_transform(imputed),
    columns=numeric_columns,
    index=df.index
)

df[numeric_columns] = imputed

save_path = os.path.join('/data/data3/imputed_files', f'{npts}-em.csv')

df.to_csv(save_path, index=False)