import sys
from kaggle_environments import make

def main():
    # Setup the ConnectX environment
    env = make("connectx", debug=True)
    
    # We will test our agent against the built-in "negamax" agent.
    # The environment expects the agent module or a function.
    from src.agent import act
    
    print("Running game: My Agent vs Negamax...")
    # Using 'random' or 'negamax' as opponent. Note: Built-in negamax can be slow.
    env.run([act, "random"])
    
    # Print the result
    print("Game Over!")
    
    # Renders the game. Note: 'ipython' mode works in notebooks. 
    # For console, we can just print the final board.
    print(env.render(mode="ansi"))

if __name__ == "__main__":
    main()
