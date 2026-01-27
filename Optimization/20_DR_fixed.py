# This file exposes default load portfolio to fixed prices
# Produces data to Figure E4 - E8

import pandas as pd
import datetime
import os
from benchmarking_fixed import grid_search
import sys

# Specify run and settings file
run_input = 'paper_240630_AugHighSto'
run = 'paper_240630_AugHighSto_DR'
df_settings = pd.read_csv('Input_Data/'+run+'.csv', dtype={'Load_ID': str}, index_col=[0])

# Select relevant parametrization
start = int(sys.argv[1])
end = int(sys.argv[2])

# Specify reference scenario / no DR compared to which DR is computed
ref_ind_code = '00_0537' # for default DR functions

# Creates results file for specified run if not existent yet
results = 'Results_' + run  # settings file should be identical with results file
if not os.path.exists(results):
    os.makedirs(results)

# Create scenario, optimize, and evaluate for selected parametrization
# Only use one scenario for DR functions
for scenario in range(1):
    # Specify load portfolios to create DR functions for
    for ind in range(start,end + 1):
        print('Run ' + str(ind) + ' at time ' + str(datetime.datetime.now().time()))
        ind_code = "{:02d}".format(int(scenario)) + '_' + "{:04d}".format(int(ind))

        # Which prices to evaluate DR functions for
        list_prices = [1.0, 2.0, 3.0, 4.0, 5.0] # if Sec 3 / DR functions

        # Run
        grid_search(None, results, df_settings.loc[ind],run,run_input,scenario,ind, list_prices, ref_ind_code=ref_ind_code)