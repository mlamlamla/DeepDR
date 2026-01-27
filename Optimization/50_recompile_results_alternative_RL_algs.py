# Recompile results produced by 40_run_alternative_RL_algs.py

import pandas as pd
from tqdm import tqdm

# Paths
input_path = 'Input_Data/'
result_path = 'Results_paper_240630_AugHighSto/'
ind = 0

# Date of compilation
sep_eval = '240824'

# Settings
df_settings_RL = pd.read_csv(input_path + 'df_settings_RL_240630_AugHighSto_rnd.csv',index_col=[0])

# Results
df_results_RL = pd.DataFrame(columns=['sc','ind', 'ID'] + df_settings_RL.columns.to_list() + ['av_R'])

# Iterate
for ID in tqdm(df_settings_RL.index):
    algorithm = df_settings_RL['algorithm'].loc[ID]
    for sc in range(20):
        # Get test data
        file_name_test = str(sc).zfill(2) + '_' + str(ind).zfill(4) + '_test_' + algorithm + '_' + str(ID).zfill(3) + '.txt'
        try:
            # Evaluate
            df_test = pd.read_table(result_path + file_name_test,sep=';')
            # Get last test run, if multiple ones are stores in one file
            last_index = df_test.loc[df_test['Rewards'] == 'Rewards'].index.to_list()[-1] # if it was written multiple times because of multiple runs, use last one
            df_test = df_test.loc[(last_index + 1):]
            df_test['Rewards'] = df_test['Rewards'].astype(float)
            df_test.index = range(len(df_test))
            # Save
            mean_reward = df_test['Rewards'].mean()
            # Store results
            df = pd.DataFrame(columns=df_results_RL.columns,data=[[sc,ind,ID] + df_settings_RL.loc[ID].tolist()+[mean_reward]])
            df_results_RL = pd.concat([df_results_RL,df])
        except:
            print('Not found: ' + file_name_test)

df_results_RL.to_csv(result_path + 'df_results_RL_compiled_'+sep_eval+'.csv')
