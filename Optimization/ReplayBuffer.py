# -*- coding: utf-8 -*-
"""
Creates the Replay Buffer for training
"""

from collections import deque
import random
import pandas as pd

class ReplayBuffer_Exp(object):

    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.num_experiences = 0
        self.buffer = deque()

    def getBatch(self, batch_size):
        # Randomly sample batch_size examples
        if self.num_experiences < batch_size:
            return random.sample(self.buffer, self.num_experiences)
        else:
            return random.sample(self.buffer, batch_size)

    def getBatch_event(self, batch_size, event):
        # Randomly sample batch_size examples
        buffer_event = self.buffer.copy()
        buffer_event = buffer_event[buffer_event[:,-1] == event]
        if self.num_experiences < batch_size:
            return random.sample(self.buffer, self.num_experiences)
        else:
            return random.sample(self.buffer, batch_size)

    def size(self):
        return self.buffer_size

    def add(self, state, action, reward_for, reward_Nfor, new_state, event, e):
        experience = (state, action, reward_for, reward_Nfor, new_state, event, e)
        if self.num_experiences < self.buffer_size:
            self.buffer.append(experience)
            self.num_experiences += 1
        else:
            self.buffer.popleft()
            self.buffer.append(experience)

    def count(self):
        # if buffer is full, return buffer size
        # otherwise, return experience counter
        return self.num_experiences

    def erase(self):
        self.buffer = deque()
        self.num_experiences = 0
        
    def save_buffer(self, loss):
        df_history = pd.DataFrame(index=range(self.num_experiences),columns=['s_t','p_vec_f','r_for','r_Nfor','s_t1','event','e'])
        i = 0
        for element in self.buffer:
            episode = element[-1]
            try:
                loss_t = loss[episode]
            except:
                loss_t = 0
            try:
                df_history.at[i,:] = element + (loss_t,)
            except:
                df_history.at[i,:] = element
            i += 1
        return df_history
