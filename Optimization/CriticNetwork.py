# -*- coding: utf-8 -*-
"""
Creates DDPG critique network
"""

import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior() 
from tensorflow.python.keras.initializers import RandomUniform
from tensorflow.python.keras.models import Model
from tensorflow.python.keras.layers import Dense, Input, add
from tensorflow.python.keras import regularizers
from tensorflow.keras.optimizers import Adam

class CriticNetwork(object):
    def __init__(self, sess, NN_c, state_size, action_size, BATCH_SIZE, TAU, LEARNING_RATE, results,scenario,transfer_model_id):
        self.sess = sess
        self.BATCH_SIZE = BATCH_SIZE
        self.TAU = TAU
        self.LEARNING_RATE = LEARNING_RATE
        self.action_size = action_size
        
        sess = tf.Session()

        #Now create the model
        if transfer_model_id is None:
            print('Train a new model')
            self.model, self.action, self.state = self.create_critic_network(NN_c, state_size, action_size, seed=int(scenario))  
            self.target_model, self.target_action, self.target_state = self.create_critic_network(NN_c, state_size, action_size, seed=int(scenario))  
        else:
            print('Use another model to initialize: ' + str(transfer_model_id))
            transfer_ind_code = results+'/'+ "{:02d}".format(int(scenario))+'_'+"{:04d}".format(int(transfer_model_id))
            self.model, self.action, self.state = self.load_critic_network(transfer_ind_code,'critic')  
            self.target_model, self.target_action, self.target_state = self.load_critic_network(transfer_ind_code,'critic_target')  
        
        self.action_grads = tf.gradients(self.model.output, self.action)  #GRADIENTS for policy update
        if transfer_model_id is None:
            self.sess.run(tf.initialize_all_variables())

    def gradients(self, states, actions):
        return self.sess.run(self.action_grads, feed_dict={
            self.state: states,
            self.action: actions
        })[0]

    def target_train(self):
        critic_weights = self.model.get_weights()
        critic_target_weights = self.target_model.get_weights()
        for i in range(len(critic_weights)):
            critic_target_weights[i] = self.TAU * critic_weights[i] + (1.0 - self.TAU)* critic_target_weights[i]
        self.target_model.set_weights(critic_target_weights)

    def create_critic_network(self, NN_c, state_size,action_dim, seed=None):
        HIDDEN1_UNITS = NN_c[0]
        HIDDEN2_UNITS = NN_c[1]
        
        print("Now we build the model")
        # DDPG on Torc: relu / linear
        # Lillicrap: relu / relu
        S = Input(shape=[state_size])  
        w1 = Dense(HIDDEN1_UNITS, activation='relu', kernel_initializer=RandomUniform(minval=-1.0/np.sqrt(state_size), maxval=1.0/np.sqrt(state_size), seed=seed),kernel_regularizer=regularizers.l2(0.01))(S)

        # Torc: lin
        A = Input(shape=[action_dim],name='action2')

        # Torc: line
        h2 = add([w1,A])
        h3 = Dense(HIDDEN2_UNITS, activation='relu', kernel_initializer=RandomUniform(minval=-1.0/np.sqrt(HIDDEN2_UNITS), maxval=1.0/np.sqrt(HIDDEN2_UNITS), seed=seed),kernel_regularizer=regularizers.l2(0.01))(h2)

        V = Dense(1,activation='linear', kernel_initializer=RandomUniform(minval=-0.003, maxval=0.003, seed=seed),kernel_regularizer=regularizers.l2(0.01))(h3)   #action_dim

        model = Model([S,A],V)
        adam = Adam(lr=self.LEARNING_RATE)

        model.compile(loss='mse', optimizer=adam)
        
        return model, A, S 
    
    def load_critic_network(self,transfer_ind_code,name):
        model = tf.keras.models.load_model(transfer_ind_code+'_'+name+'.h5') # "actormodel.h5"
        A = model.input[1]
        S = model.input[0]     
        return model, A, S
