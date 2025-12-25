import numpy as np
from multiagent.core import Agent, Landmark, World
from multiagent.scenario import BaseScenario


class Scenario(BaseScenario):
    def make_world(self):
        world = World()
        # set any world properties first
        world.dim_c = 2
        num_thief = 1
        num_police = 3
        num_agents = num_police + num_thief
        num_landmarks = 1  # treasure (always present)

        # add agents
        world.agents = [Agent() for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = "agent %d" % i
            agent.collide = True
            agent.silent = True
            # First num_police agents are police (adversaries), rest are thief (good agent)
            agent.adversary = True if i < num_police else False
            # Same size and speed settings as predator-prey
            agent.size = 0.075 if agent.adversary else 0.05
            agent.accel = 3.0 if agent.adversary else 4.0
            agent.max_speed = 1.0 if agent.adversary else 1.3

        # add treasure landmark
        world.landmarks = [Landmark() for i in range(num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = "treasure %d" % i
            landmark.collide = False  # Treasure doesn't block movement
            landmark.movable = False
            landmark.size = 0.1  # Visible size for treasure
            landmark.boundary = False

        # Store config parameters (will be set by environment wrapper)
        self.R_treasure = 10.0
        self.R_catch = 10.0
        self.r_treasure = 0.1  # radius for treasure collection
        self.r_catch = None  # Use collision detection (agent.size + agent.size)
        self.terminate_on_catch = True

        # make initial conditions
        self.reset_world(world)
        return world

    def reset_world(self, world):
        # random properties for agents
        for i, agent in enumerate(world.agents):
            agent.color = (
                np.array([0.35, 0.85, 0.35])
                if not agent.adversary
                else np.array([0.85, 0.35, 0.35])
            )

        # treasure color (gold/yellow)
        for i, landmark in enumerate(world.landmarks):
            landmark.color = np.array([1.0, 0.84, 0.0])  # Gold color

        # set random initial states
        for agent in world.agents:
            agent.state.p_pos = np.random.uniform(-1, +1, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)

        # Place treasure at random position
        for i, landmark in enumerate(world.landmarks):
            if not landmark.boundary:
                landmark.state.p_pos = np.random.uniform(-0.9, +0.9, world.dim_p)
                landmark.state.p_vel = np.zeros(world.dim_p)

    def respawn_thief(self, world):
        """Respawn thief at random position after catch (if not terminating)."""
        thief = self.thief_agents(world)[0]
        thief.state.p_pos = np.random.uniform(-1, +1, world.dim_p)
        thief.state.p_vel = np.zeros(world.dim_p)

    def respawn_treasure(self, world):
        """Respawn treasure at random position after collection."""
        for landmark in world.landmarks:
            if not landmark.boundary:
                landmark.state.p_pos = np.random.uniform(-0.9, +0.9, world.dim_p)
                landmark.state.p_vel = np.zeros(world.dim_p)

    def benchmark_data(self, agent, world):
        # returns data for benchmarking purposes
        if agent.adversary:
            collisions = 0
            for a in self.thief_agents(world):
                if self.is_collision(a, agent):
                    collisions += 1
            return collisions
        else:
            return 0

    def is_collision(self, agent1, agent2):
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        dist_min = agent1.size + agent2.size
        return True if dist < dist_min else False

    def is_treasure_collected(self, agent, treasure):
        """Check if agent is within r_treasure distance of treasure."""
        delta_pos = agent.state.p_pos - treasure.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        return True if dist < self.r_treasure else False

    # return all agents that are not adversaries (thieves)
    def thief_agents(self, world):
        return [agent for agent in world.agents if not agent.adversary]

    # return all adversarial agents (police)
    def police_agents(self, world):
        return [agent for agent in world.agents if agent.adversary]

    def reward(self, agent, world):
        # Main reward logic for thief-police game
        main_reward = (
            self.police_reward(agent, world)
            if agent.adversary
            else self.thief_reward(agent, world)
        )
        return main_reward

    def thief_reward(self, agent, world):
        """Reward for thief agent."""
        rew = 0.0
        police = self.police_agents(world)
        treasure = world.landmarks[0]  # Single treasure

        # Check if thief collected treasure
        if self.is_treasure_collected(agent, treasure):
            rew += self.R_treasure

        # Check if thief was caught by police
        if agent.collide:
            for p in police:
                if self.is_collision(p, agent):
                    rew -= self.R_catch

        # Penalty for exiting the screen (same as predator-prey)
        def bound(x):
            if x < 0.9:
                return 0
            if x < 1.0:
                return (x - 0.9) * 10
            return min(np.exp(2 * x - 2), 10)

        for p in range(world.dim_p):
            x = abs(agent.state.p_pos[p])
            rew -= bound(x)

        return rew

    def police_reward(self, agent, world):
        """Reward for police agent."""
        rew = 0.0
        thieves = self.thief_agents(world)
        treasure = world.landmarks[0]  # Single treasure

        # Check if any thief collected treasure (all police get negative reward)
        for thief in thieves:
            if self.is_treasure_collected(thief, treasure):
                rew -= self.R_treasure

        # Check if this police caught thief
        if agent.collide:
            for thief in thieves:
                if self.is_collision(agent, thief):
                    rew += self.R_catch

        return rew

    def observation(self, agent, world):
        # Same observation format as predator-prey
        # get positions of all entities (treasure) in this agent's reference frame
        entity_pos = []
        for entity in world.landmarks:
            if not entity.boundary:
                entity_pos.append(entity.state.p_pos - agent.state.p_pos)

        # communication of all other agents
        comm = []
        other_pos = []
        other_vel = []
        for other in world.agents:
            if other is agent:
                continue
            comm.append(other.state.c)
            other_pos.append(other.state.p_pos - agent.state.p_pos)
            if not other.adversary:
                other_vel.append(other.state.p_vel)

        return np.concatenate(
            [agent.state.p_vel]
            + [agent.state.p_pos]
            + entity_pos
            + other_pos
            + other_vel
        )
