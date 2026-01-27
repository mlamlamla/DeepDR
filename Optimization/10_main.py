# Runs Deep DR program and relevant benchmarks

# Import modules
import pandas as pd
import os
import datetime
import online_DDPG_forward_redBM as DDPG
from tools import create_events_AR
import sys

# Select relevant parametrization
start = int(sys.argv[1])
end = int(sys.argv[2])

# Specify run and settings file
run = 'paper_240630_AugHighSto'
df_settings = pd.read_csv('Input_Data/' + run + '.csv', dtype={'Load_ID': str}, index_col=[0])

# Creates results file for specified run if not existent yet
results = 'Results_' + run
if not os.path.exists(results):
    os.makedirs(results)

# Create scenario, optimize, and evaluate for selected parametrization
for ind in range(start, end+1):
    for scenario in range(20): # Default: 20 random runs for each scenario
        ind_code = "{:02d}".format(int(scenario)) + '_' + "{:04d}".format(int(ind))
        print('Run ' + str(ind_code) + ' at time ' + str(datetime.datetime.now().time()))

        # Load wholesale market price time series for training and testing
        try:
            # Read from Input_Data folder
            df_training = pd.read_csv('Input_Data/' + run + '_' + ind_code + '_training.csv')
            df_test = pd.read_csv('Input_Data/' + run + '_' + ind_code + '_test.csv')
            test_training_available = True
            print('Existing training and test data loaded')
        except:
            # Create WS market scenario if not existent yet: wholesale market price time series for training and testing
            create_events_AR(df_settings.loc[ind], run, ind_code)
            test_training_available = False
            print('New training and test data created')

        # Do optimization and benchmarks
        if True:
            # Run DDPG and benchmarks
            reduction_SO, e = DDPG.DDPG(results, df_settings.loc[ind], run, scenario, ind)
        else:
            print('Error training policy for ' + ind_code)