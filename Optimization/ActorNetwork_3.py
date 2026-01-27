# -*- coding: utf-8 -*-
"""
Creates DDPG actor network
"""

import numpy as np
# import math
# from keras.initializers import normal, identity, VarianceScaling

# from keras.models import model_from_json
# from keras.models import Sequential
# from keras.engine.training import collect_trainable_weights
# from keras.layers import Activation, Dense, Flatten, Input, merge, Lambda, Concatenate
# from keras.optimizers import Adam
# from keras.layers.normalization import BatchNormalization

# import tensorflow as tf
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

from tensorflow.python.keras.initializers import RandomUniform
from tensorflow.python.keras.models import Model
from tensorflow.python.keras.layers import Dense, Input

# Define actor network
class ActorNetwork(object):
    def __init__(self, sess, NN_a, state_size, action_size, BATCH_SIZE, TAU, LEARNING_RATE, results, scenario,
                 transfer_model_id):
        self.sess = sess
        self.BATCH_SIZE = BATCH_SIZE
        self.TAU = TAU
        self.LEARNING_RATE = LEARNING_RATE

        sess = tf.Session()
        # K.set_session(sess)
        # K.backend.set_session(sess) #

        # Now create the model
        if transfer_model_id is None:
            print('Train a new model')
            self.model, self.weights, self.state = self.create_actor_network(NN_a, state_size, action_size, seed=int(scenario))
            self.target_model, self.target_weights, self.target_state = self.create_actor_network(NN_a, state_size,
                                                                                                  action_size, seed=int(scenario))
        else:
            print('Use another model to initialize: ' + str(transfer_model_id))
            transfer_ind_code = results + '/' + "{:02d}".format(int(scenario)) + '_' + "{:04d}".format(
                int(transfer_model_id))
            self.model, self.weights, self.state = self.load_actor_network(transfer_ind_code, 'actor')
            self.target_model, self.target_weights, self.target_state = self.load_actor_network(transfer_ind_code,
                                                                                                'actor_target')
        self.action_gradient = tf.placeholder(tf.float32, [None, action_size])
        self.params_grad = tf.gradients(self.model.output, self.weights, -self.action_gradient)  # - !!!!!
        grads = zip(self.params_grad, self.weights)
        adam = tf.keras.optimizers.Adam(LEARNING_RATE)
        self.optimize = adam.apply_gradients(grads)
        if transfer_model_id is None:
            self.sess.run(tf.initialize_all_variables())

    def train(self, states, action_grads):
        self.sess.run(self.optimize, feed_dict={
            self.state: states,
            self.action_gradient: action_grads
        })

    def target_train(self):
        actor_weights = self.model.get_weights()  # re-trained
        actor_target_weights = self.target_model.get_weights()  # old weights
        for i in range(len(actor_weights)):
            actor_target_weights[i] = self.TAU * actor_weights[i] + (1 - self.TAU) * actor_target_weights[i]
        self.target_model.set_weights(actor_target_weights)

    def create_actor_network(self, NN_a, state_size, action_dim, seed=None):
        print('Seed of actor: ' + str(seed))
        S = Input(shape=[state_size])
        h0 = Dense(NN_a[0], activation='relu', kernel_initializer=RandomUniform(minval=-1.0 / np.sqrt(state_size),
                                                                                maxval=1.0 / np.sqrt(state_size),seed=seed))(S)
        h1 = Dense(NN_a[1], activation='relu',
                   kernel_initializer=RandomUniform(minval=-1.0 / np.sqrt(NN_a[0]), maxval=1.0 / np.sqrt(NN_a[0]),
                                                    seed=seed))(h0)
        V = Dense(1, activation='tanh', kernel_initializer=RandomUniform(minval=-0.003, maxval=0.003, seed=seed))(h1)
        model = Model(S, V)

        return model, model.trainable_weights, S

    def load_actor_network(self, transfer_ind_code, name):
        model = tf.keras.models.load_model(transfer_ind_code + '_' + name + '.h5')  # "actormodel.h5"
        S = model.input
        return model, model.trainable_weights, S
