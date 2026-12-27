import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score
from scipy.sparse.csgraph import connected_components

# Read data and do brief cleaning
data = pd.read_csv('data/nlx_job_info_Occ8.tsv', sep = '\t', header = 0)
name_codes = pd.read_csv('data/occupation_data.csv', header = 0)
sector_codes = pd.read_csv('data/SOC_Structure.csv', header = 0)

data = data.dropna(subset=['occ8'])

job_df = pd.merge(data, name_codes, how='inner', left_on='occ8', right_on='O*NET-SOC Code')
job_df['sector'] = job_df['O*NET-SOC Code'].str.split('-').str[0]
sector_codes['sector'] = sector_codes['Major Group'].str.split('-').str[0]
sector_codes = sector_codes.dropna(subset=['sector'])
sector_codes['sector_name'] = sector_codes['SOC or O*NET-SOC 2019 Title']
job_df = pd.merge(job_df, sector_codes, how='left', left_on='sector', right_on='sector')
job_df = job_df[['month_year', 'occ8', 'Title', 'sector', 'sector_name' ,'num_jobs']]
job_df['month_year'] = pd.to_datetime(job_df['month_year'], format='%m_%Y')
job_df.columns = ['date', 'job_code', 'job_title', 'sector_code', 'sector_name', 'num_jobs']

# Leave the cleaned original data and do Data Preprocessing for analysis
df = job_df[['date', 'sector_code', 'sector_name', 'num_jobs']]
df = df.groupby(['date', 'sector_code', 'sector_name'])['num_jobs'].sum().reset_index()
df['change_rate'] = df.groupby('sector_code')['num_jobs'].pct_change()

df_sector_match = df[df['date'] == '2020-12-01'][['sector_code' ,'sector_name']].reset_index(drop = True)

# EDA
sns.lineplot(data=df, x='date', y='change_rate', hue='sector_code')
plt.legend(bbox_to_anchor = (1,1), fontsize = 6)
plt.tight_layout()
plt.savefig('change_rate_by_sector_EDA.png', dpi = 600)
plt.close()

# Abnormal soar in 2016 with some sectors change rate soaring up to about 400%. 
# Further check the data
mask = df['change_rate'] > 1.5
masked_df = df[mask]

# print(masked_df[['date', 'sector_name', 'change_rate']], masked_df.shape)
# print('\n')
# print(df[df['date'].isin(['2015-12-01', '2016-01-01'])])
opening_201512 = df[df['date'] == '2015-12-01']['num_jobs'].sum()
opening_201601 = df[df['date'] == '2016-01-01']['num_jobs'].sum()

# print(opening_201601/opening_201512 - 1)

df_T = df.pivot(
    index = 'sector_code',
    columns = 'date',
    values = 'change_rate'
    )
df_T = df_T.iloc[:, 1:]


# Build Adjacency Matrix first for the clustering.
def distance(a, b):
    distances = []
    a = list(a)
    b = list(b)
    for i, j in zip(a,b):
        dist = (i-j)**2
        distances.append(dist)
    return np.sqrt(np.sum(distances))

euc_dist = pd.DataFrame()
for i in range(df_T.shape[0]):
    euc_row = []
    for j in range(df_T.shape[0]):
        dist = distance(df_T.iloc[i, :], df_T.iloc[j, :])
        euc_row.append(dist)
    euc_row = pd.Series(euc_row)
    euc_dist = pd.concat([euc_dist, euc_row], axis = 1)

euc_dist.index = df_T.index
euc_dist.columns = df_T.index

# euc_dist_mean = euc_dist.mean(axis = 1).mean(axis = 0)
# print(f"Avg distance: {euc_dist_mean}")


# Train Spectral Clustering model on various parameters and evaluate via Silhouette Score
param = np.arange(0.9, 1.4, 0.1)
labels = []
sil_scores = []
for p in param:
    A = (euc_dist < p).to_numpy()
    np.fill_diagonal(A, False)
    model = SpectralClustering(
        n_clusters = 2,
        affinity='precomputed',
        random_state = 6740
    )
    label = model.fit_predict(A)
    results = pd.DataFrame({
        'sector': df_sector_match['sector_name'].to_numpy(),
        'cluster': label},
                           index = df_T.index)
    
    sil_score = silhouette_score(
        euc_dist,
        label,
        metric = 'precomputed'
    )
    labels.append(label)
    sil_scores.append(sil_score)
    
    # print(f"Epsilon parameter: {p}")
    # print(f"label : {results}")
    # print(f"Silhoutte Score: {sil_score}")

   
# Validate the result and clustering
best_param_label = labels[np.argmax(sil_scores)]
best_param_label = pd.DataFrame(best_param_label, index = df_T.index)
best_param_label.columns = ['label']
df_label = pd.merge(df, best_param_label, how='left', left_on = 'sector_code', right_index = True)

sns.lineplot(data = df_label, x = 'date', y = 'change_rate', hue = 'label',
             units = 'sector_code', estimator = None)
plt.legend()
plt.savefig('Non_filtered_label.png', dpi = 600)
plt.close()


# Exclude outlier data (year 2016 and 2017) and perfrom Spectral Clustering
df_filter = df[df['date'] >= '2018-01-01']
df_T = df_filter.pivot(
    index = 'sector_code',
    columns = 'date',
    values = 'change_rate'
    )

euc_dist = pd.DataFrame()
for i in range(df_T.shape[0]):
    euc_row = []
    for j in range(df_T.shape[0]):
        dist = distance(df_T.iloc[i, :], df_T.iloc[j, :])
        euc_row.append(dist)
    euc_row = pd.Series(euc_row)
    euc_dist = pd.concat([euc_dist, euc_row], axis = 1)

euc_dist.index = df_T.index
euc_dist.columns = df_T.index

param = np.arange(0.9, 1.4, 0.1)

for p in param:
    A = (euc_dist < p).to_numpy()
    np.fill_diagonal(A, False)

    ### hyperparameter exploration
    clusters = np.arange(2, 6, 1)
    sil_scores = []

    for cluster in clusters:
        model = SpectralClustering(
                n_clusters = cluster,
                affinity='precomputed',
                random_state = 6740
            )
        label = model.fit_predict(A)
        sil_score = silhouette_score(
            euc_dist,
            label,
            metric = 'precomputed'
        )
        sil_scores.append(sil_score)

    sil_by_num_clusters = pd.DataFrame({
        'n_cluster': clusters,
        'sil_score': sil_scores
    })

    plt.plot(sil_by_num_clusters['n_cluster'], 
             sil_by_num_clusters['sil_score'],
             label = f"Epsilon {p.round(1)}")
    plt.xlabel('n cluster')
    plt.ylabel('Silhouette Score')
    plt.xticks([2,3,4,5])

plt.legend()
plt.title("Silhouette Score by Number of Clusters")
plt.tight_layout()
plt.savefig(f"Silhouette Score by n clusters.png")
plt.close()



labels = []
sil_scores = []
for p in param:
    A = (euc_dist < p).to_numpy()
    np.fill_diagonal(A, False)
    model = SpectralClustering(
        n_clusters = 2,
        affinity='precomputed',
        random_state = 6740
    )
    label = model.fit_predict(A)
    results = pd.DataFrame({
        'sector': df_sector_match['sector_name'].to_numpy(),
        'cluster': label},
                           index = df_T.index)
    
    sil_score = silhouette_score(
        euc_dist,
        label,
        metric = 'precomputed'
    )
    labels.append(label)
    sil_scores.append(sil_score)
    
    # print(f"Epsilon parameter: {p}")
    # print(f"label : {results}")
    # print(f"Silhoutte Score: {sil_score}")

best_param_label = labels[np.argmax(sil_scores)]
best_param_label = pd.DataFrame(best_param_label, index = df_T.index)
best_param_label.columns = ['label']
df_label = pd.merge(df_filter, best_param_label, how='left', left_on = 'sector_code', right_index = True)

sns.lineplot(data = df_label, x = 'date', y = 'change_rate', hue = 'label',
             units = 'sector_code', estimator = None, hue_order=[1,0])
plt.legend()
plt.savefig('Filtered_label.png', dpi = 600)
plt.close()


# Monthly job postings change rate might fluctuate excessively on outliers.
# Try the analysis with MA(3) to better detect longer-term simlarities with less affect of outliers.
df_ma3 = df.copy()
df_ma3 = df_ma3[df_ma3['date'] >= '2018-01-01']
df_ma3 = df_ma3.sort_values(['sector_code', 'date'])
df_ma3['ma3'] = df_ma3.groupby('sector_code')['num_jobs'].transform(
    lambda x: x.rolling(3).mean()
)
df_ma3['ma3_stded'] = (df_ma3['ma3'] - df_ma3.groupby('sector_code')['ma3'].transform('mean')) / df_ma3.groupby('sector_code')['ma3'].transform('std')

df_ma3_T = df_ma3.pivot(
    index = 'sector_code',
    columns = 'date',
    values = 'ma3_stded'
    )
df_ma3_T = df_ma3_T.dropna(axis=1)

ma3_euc_dist = pd.DataFrame()
for i in range(df_ma3_T.shape[0]):
    euc_row = []
    for j in range(df_ma3_T.shape[0]):
        dist = distance(df_ma3_T.iloc[i, :], df_ma3_T.iloc[j, :])
        euc_row.append(dist)
    euc_row = pd.Series(euc_row)
    ma3_euc_dist = pd.concat([ma3_euc_dist, euc_row], axis = 1)

ma3_euc_dist.index = df_ma3_T.index
ma3_euc_dist.columns = df_ma3_T.index

# print(ma3_euc_dist.mean(axis = 1).mean(axis = 0))

param = np.arange(3, 4.5, step = 0.3)
ma3_labels = []
ma3_sil_scores = []
for p in param:
    A = (ma3_euc_dist < p).to_numpy()
    np.fill_diagonal(A, False)
    model = SpectralClustering(
        n_clusters = 2,
        affinity='precomputed',
        random_state = 6740
    )
    label = model.fit_predict(A)
    results = pd.DataFrame({
        'sector': df_sector_match['sector_name'].to_numpy(),
        'cluster': label},
                           index = df_ma3_T.index)
    
    sil_score = silhouette_score(
        ma3_euc_dist,
        label,
        metric = 'precomputed'
    )
    ma3_labels.append(label)
    ma3_sil_scores.append(sil_score)
    
    # print(f"Epsilon parameter: {p}")
    # print(f"label : {results}")
    # print(f"Silhoutte Score: {sil_score}")
    
ma3_best_param = ma3_labels[np.argmax(ma3_sil_scores)]
ma3_best_param = pd.DataFrame(ma3_best_param, index = df_ma3_T.index)
ma3_best_param.columns = ['label']
ma3_df_label = pd.merge(df_ma3, ma3_best_param, how='left', left_on = 'sector_code', right_index = True)


sns.lineplot(data = ma3_df_label, x = 'date', y = 'ma3_stded', hue = 'label',
             units = 'sector_code', estimator = None)
plt.ylabel('MA3 Standardized')
plt.legend()
plt.savefig('Filtered_ma3_label.png', dpi = 600)
plt.close()

# Save result table for report
all_results = []

experiments = [
    ('Full_MoM',
     df.pivot(index='sector_code', columns='date', values='change_rate'),
     np.arange(0.9, 1.4, 0.1)),

    ('Filtered_MoM',
     df_filter.pivot(index='sector_code', columns='date', values='change_rate'),
     np.arange(0.9, 1.4, 0.1)),

    ('MA3', df_ma3_T, np.arange(3, 4.5, 0.3))
]

for name, X, parameters in experiments:
    X = X.dropna(axis=1)
    distances = euclidean_distances(X)
    np.fill_diagonal(distances, 0)

    for p in parameters:
        A = distances < p
        np.fill_diagonal(A, False)

        label = SpectralClustering(
            n_clusters=2,
            affinity='precomputed',
            random_state=6740
        ).fit_predict(A)

        result = pd.DataFrame({
            'experiment': name,
            'epsilon': round(float(p), 2),
            'silhouette': silhouette_score(
                distances, label, metric='precomputed'
            ),
            'sector_code': X.index,
            'cluster': label
        })

        all_results.append(result)

results = pd.concat(all_results, ignore_index=True)
results = results.merge(df_sector_match, on='sector_code', how='left')
results.to_csv('all_results.csv', index=False)


# Additional-analysis. Check for seasonality in job openings.
from statsmodels.graphics.tsaplots import acf

unfiltered_acfs = []
for sector, row in df.groupby('sector_code'):
    acf_value = acf(row['change_rate'], nlags = 24, missing = 'drop')
    unfiltered_acfs.append([sector, acf_value[12], acf_value[24]])
unfilterd_acf_df = pd.DataFrame(unfiltered_acfs, columns = ['sector', 'lag 12', 'lag 24']).round(5)
plt.figure(figsize = (6, 10))
plt.axis('off')
plt.table(
    cellText=unfilterd_acf_df.values,
    colLabels=unfilterd_acf_df.columns,
    cellLoc='center',
    loc = 'center')
plt.savefig('ACF_unfiltered.png', dpi = 600, bbox_inches = 'tight')
plt.close()

filtered_acfs = []
for sector, row in df_filter.groupby('sector_code'):
    acf_value = acf(row['change_rate'], nlags = 24, missing = 'drop')
    filtered_acfs.append([sector, acf_value[12], acf_value[24]])
filterd_df = pd.DataFrame(filtered_acfs, columns = ['sector', 'lag 12', 'lag 24']).round(5)
plt.figure(figsize = (6, 10))
plt.axis('off')
plt.table(
    cellText=filterd_df.values,
    colLabels=filterd_df.columns,
    cellLoc='center',
    loc = 'center')
plt.savefig('ACF_filtered.png', dpi = 600, bbox_inches = 'tight')
plt.close()