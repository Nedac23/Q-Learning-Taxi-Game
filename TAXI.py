import random
import gym
#import gymnasium as gym
import numpy as np

print(gym.__version__)
#print(numpy.__version__)
env = gym.make('Taxi-v3')


alpha = 0.9 # learning rate
gamma = 0.95 #discount factor
epsilon = 1.0 #exploration rate 1 random actions 0 no random
epsilon_decay = 0.9995
min_epsilon = 0.01 #limits episoln decay to enusre some randomness is always present
num_episodes = 300 #number or epochs
max_steps = 100 # max number of moves allowed for each "level"

#5 x 5 gridspace for the statespace. Customer cna be in 5 different squares and  4 hotel locations. 500 states and for each state the taxi can take 4 actions.
q_table = np.zeros((env.observation_space.n,env.action_space.n)) #q table holding how many states the game can be in and how many actions can it take per state.

def choose_action(state):
  if random.uniform(0, 1) < epsilon:
    return env.action_space.sample() #take random action from action space
  else:
    return np.argmax(q_table[state, :]) # gives maximium value action for the given state
#1
#training loop
for episode in range(num_episodes):
  state, _= env.reset()
#  print(f"Initial state: {state}")
#  print(f"Initial info: {info}")
  done = False
  print(f"Episode {episode+1}/{num_episodes} started.")
  print("Gets past state")
  #take steps until reach max steps value
  for step in range(max_steps):
    action = choose_action(state) #choose action using above function
   
    #take the action and return reward
    next_state, reward, done, truncated, info = env.step(action)

    #value of previous state
    old_value = q_table[state,action]
    #value of current state 
    next_max = np.max(q_table[next_state,:])

    #update qtable value 
    #                                 value at previous state      reward + gamma * current state value
    q_table[state,action] = (1-alpha) * old_value + alpha * (reward + gamma * next_max)

    state = next_state

    if done or truncated:
        break
  
  epsilon = max(min_epsilon, epsilon * epsilon_decay)#updates epsilon
env = gym.make('Taxi-v3', render_mode='human')
#2

#visulize the game and the perfomace of the model for levels
for episode in range(10):
  state, _= env.reset()
  done = False
  print('Episode', episode)

  for step in range(max_steps):
    env.render()
    action = np.argmax(q_table[state, :]) #follows the q table to get best values no random values
    next_state, reward, done, truncated, info = env.step(action)
    state = next_state
    if done or truncated:
      env.render()
      print('Finished Episode', episode, 'with reward', reward)
      break
env.close()
