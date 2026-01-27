# -*- coding: utf-8 -*-
"""
Defines class storage
"""
#from abc import ABCMeta, abstractmethod
import sys
import pandas as pd
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

#class FlexLoadType(object):
#    __metaclass__ = ABCMeta

class Storage:
    def __init__(self, SOC_max, u_max, eff, SOC_t=0):
        self.loadno = '0'
        self.loadtype = 'storage'
        self.SOC_max = SOC_max
        self.u_max = u_max
        self.eff = eff
        self.SOC_t = SOC_t #at the beginning of the period / SOC_t = SOC_0
        
    def gen_ID(self):
        ID_name = 'SOC'+str(self.SOC_max)+'u'+str(self.u_max) +'%'
        ID_name += '%02d' % int(round((1-self.eff)*100,0))
        return ID_name
    
    def set_SOC(self, SOC):
        self.SOC_t = SOC
        
    def to_string(self):
        return 'Storage(SOC_max='+str(self.SOC_max)+',u_max='+str(self.u_max)+',eff='+str(self.eff)+',SOC_t='+str(self.SOC_t)+')'
        
class Shiftable:
    def __init__(self, duration, power, start=0, end=24, repeat=None, state=0, costs=[]):
        self.loadno = '1'
        self.loadtype = 'shiftable'
        self.start = start #default: within a day
        self.end = end
        self.repeat = repeat #in hours if repeated
        self.state = state
        self.duration = duration
        self.window = self.end-self.start+1
        #Load vector
        if type(power) is not list:
            self.power = [power]*(duration+1) #at the beginning of the period / SOC_t = SOC_0
        else:
            if len(power) == duration:
                self.power = power + [0]
            else:
                print('Load vector of shiftable load does not correspond to duration.')
                sys.exit() 
        #Cost vector for shifting
        if costs == []:
            self.costs = [0.0]*(end-start+1) 
        else:
            if len(costs)==(end-start+1):
                self.costs = costs + [10e9]
            else:
                print('Cost vector of shiftable load does not correspond to maximum duration.')
                print(power)
                sys.exit()           
        
    def gen_ID(self):
        ID_name = str(self.power[:-1])
        ID_name += ('%02d' % self.start) + ('%02d' % self.end) + str(self.repeat)
        return ID_name
    
    def next_state(self):
        self.state = self.state+1
        
    def set_state(self, state):
        self.state = state
        
    def to_string(self):
        return 'Shiftable(duration='+str(self.duration)+',power='+str(self.power[:-1])+',start='+str(self.start)+',end='+str(self.end)+',repeat='+str(self.repeat)+',state='+str(self.state)+',costs='+str(self.costs[:-1])+')'
    

class Interruptible:
    def __init__(self, duration, power, start=0, end=24, repeat=None, state=0, costs=[]):
        self.loadno = '3'
        self.loadtype = 'interruptible'
        self.start = start #default: within a day
        self.end = end
        self.repeat = repeat #in hours if repeated
        self.state = state
        self.duration = duration
        self.window = self.end-self.start+1 #potential dispatch window
        #Load vector
        if type(power) is not list:
            self.power = [power]*(duration+1) #at the beginning of the period / SOC_t = SOC_0
        else:
            if len(power) == duration:
                self.power = power + [0]
            else:
                print('Load vector of shiftable load does not correspond to duration.')
                sys.exit() 
        #Cost vector for shifting
        if costs == []:
            self.costs = [0.0]*(end-start+1) 
        else:
            if len(costs)==(end-start+1):
                self.costs = costs + [10e9]
            else:
                print('Cost vector of shiftable load does not correspond to maximum duration.')
                print(power)
                sys.exit()
        
    def gen_ID(self):
        ID_name = str(self.power[:-1])
        ID_name += ('%02d' % self.start) + ('%02d' % self.end) + str(self.repeat)
        return ID_name
    
    def next_state(self):
        self.state = self.state+1
        
    def set_state(self, state):
        self.state = state
        
    def to_string(self):
        return 'Interruptible(duration='+str(self.duration)+',power='+str(self.power[:-1])+',start='+str(self.start)+',end='+str(self.end)+',repeat='+str(self.repeat)+',state='+str(self.state)+',costs='+str(self.costs[:-1])+')'
        
class Elastic:
    def __init__(self, load_ID, d_price=0, d_demand=0, df_profile=None):
        self.load_ID = load_ID
        self.loadno = '2'
        self.loadtype = 'elastic'
        self.d_price = d_price
        self.d_demand = d_demand
        
        if df_profile:
            self.df_profile = df_profile
            self.df_profile.set_index(['Time','Hour'], inplace=True) #before ['Hour','Time']
        else:
            self.df_profile = gen_profile(load_ID)
            #self.df_profile.set_index(['Time','Hour'], inplace=True) #before ['Hour','Time']
        
        if not isinstance(d_price, float):
            raise TypeError('d_price must be set to a positive number')
        elif d_price < 0:
            raise TypeError('d_price must be set to a positive number')
        if not isinstance(d_demand, float):
            raise TypeError('d_demand must be set to a positive number')
        elif d_price < 0:
            raise TypeError('d_demand must be set to a positive number')
        
    def gen_ID(self):
        ID_name = ('%03d' % (self.d_price*100)) + ('%03d' % (self.d_demand*100))
        return ID_name
    
    def to_string(self):
        return 'Elastic(load_ID=\''+str(self.load_ID)+'\',d_price='+str(self.d_price)+',d_demand='+str(self.d_demand)+')'
    
def gen_profile(load_ID):
    try:
        df_profile = pd.DataFrame()
        df_profile = pd.read_csv('Input_Data/'+load_ID+'.csv',index_col='Hour',parse_dates=['Time'])
        df_profile.fillna(method='ffill') #Daylight saving
        #Eliminate weekend days
        #print(df_profile)
        df_profile['weekday'] = df_profile['Time'].dt.dayofweek
        #print('Weekend days removed!')
        df_profile.drop(df_profile.loc[df_profile['weekday'] == 5].index,axis=0,inplace=True) #for 2017
        df_profile.drop(df_profile.loc[df_profile['weekday'] == 6].index,axis=0,inplace=True)
        if len(df_profile) == 0:
            sys.exit('df_profile returned empty after weekend day removal')
        return df_profile
    except:
        sys.exit('No such load profile file')