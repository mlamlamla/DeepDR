# This file downloads system data of CAISO
# Output system demand: 'Input_Data/SystemDemand_' + str(year) + str(month).zfill(2) + '.csv'
# Output node-specific prices: 'Input_Data/' + node + '_' +market+'_'+ str(year) + str(month).zfill(2) + '.csv'

# Import modules
from pycaiso.oasis import Node
from pycaiso.oasis import SystemDemand
from datetime import datetime
import pandas as pd

# Specify node and year
node = "GLENWOOD_6_N005"
cj = Node(node)
year = 2020
market = 'DAM'

# Create input folder
import os
if not os.path.exists('Input_Data'):
    os.makedirs('Input_Data')

# Download demand
oasis = SystemDemand()
for month in range(1,13):
	# Demand
	start = datetime(year, month, 1)
	if month < 12:
		end = datetime(year, month+1, 1)
	else:
		end = datetime(year+1, 1, 1)
	demand = oasis.get_demand_forecast(start=start, end=end)
	# Sort
	demand['INTERVALSTARTTIME_GMT'] = pd.to_datetime(demand['INTERVALSTARTTIME_GMT'])
	demand.sort_values(by='INTERVALSTARTTIME_GMT',inplace=True)
	demand.to_csv('Input_Data/SystemDemand_' + str(year) + str(month).zfill(2) + '.csv')

# Download price data
for month in range(1,13):
	start = datetime(year, month, 1)
	df_month = pd.DataFrame()
	while start.month == month:
		# Prices
		cj_lmps = cj.get_lmps(start, start + pd.Timedelta(days=7),market=market)
		if len(df_month) > 0:
			df_month = df_month.append(cj_lmps)
		else:
			df_month = cj_lmps.copy()
		df_month.to_csv( 'Input_Data/' + node + '_' +market+'_'+ str(year) + str(month).zfill(2) + '.csv')
		start = start + pd.Timedelta(days=7)