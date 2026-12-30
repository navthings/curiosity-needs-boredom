import sys
import jax, jax.numpy as jnp, optax
import matplotlib.pyplot as plt

# world
size = 7
tv = jnp.array([1, 5])
length = 50
pixels = 10
moves = jnp.array([[0, 1], [0, -1], [1, 0], [-1, 0], [0, 0]])
learnable = False

loop = jax.random.permutation(jax.random.PRNGKey(42), 2 ** pixels)

def bits(frame):
    return ((frame >> jnp.arange(pixels)) & 1).astype(jnp.float32)

def reset(key):
    frame = jax.random.randint(key, (), 0, 2 ** pixels)
    return dict(position=jnp.array([3, 3]), time=0, screen=jnp.zeros(pixels), frame=frame)

def step(state, action, key):
    position = jnp.clip(state["position"] + moves[action], 0, size - 1)
    pressed = jnp.all(position == tv) & (action == 4)
    frame = jnp.where(pressed, loop[state["frame"]], state["frame"])
    if learnable:
        picture = bits(frame)
    else:
        picture = jax.random.bernoulli(key, 0.5, (pixels,)).astype(jnp.float32)
    screen = jnp.where(pressed, picture, 0.0)
    time = state["time"] + 1
    done = time >= length
    new = dict(position=position, time=time, screen=screen, frame=frame)
    new = jax.tree.map(lambda fresh, old: jnp.where(done, fresh, old), reset(key), new)
    return new, pressed, done

def see(state):
    square = state["position"][0] * size + state["position"][1]
    grid = jax.nn.one_hot(square, size * size)
    return jnp.concatenate([grid, state["screen"]])

view = size * size + pixels

# networks
def network(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for k, inputs, outputs in zip(keys, sizes[:-1], sizes[1:]):
        weights = jax.random.normal(k, (inputs, outputs)) * jnp.sqrt(2 / inputs)
        layers.append((weights, jnp.zeros(outputs)))
    return layers

def forward(layers, x):
    for weights, bias in layers[:-1]:
        x = jax.nn.relu(x @ weights + bias)
    weights, bias = layers[-1]
    return x @ weights + bias

# training
worlds = 64
moveseach = 32

def train(curious, updates=6000, seed=0):
    key = jax.random.PRNGKey(seed)
    first, second, third, key = jax.random.split(key, 4)
    brain = network(first, [view, 64, 6])
    guesser = network(second, [view + 5, 128, view])
    brainoptimizer = optax.adam(3e-4)
    guesseroptimizer = optax.adam(1e-3)
    brainmemory = brainoptimizer.init(brain)
    guessermemory = guesseroptimizer.init(guesser)
    games = jax.vmap(reset)(jax.random.split(third, worlds))

    @jax.jit
    def update(brain, guesser, brainmemory, guessermemory, games, key):
        def play(games, k):
            seen = jax.vmap(see)(games)
            action = jax.random.categorical(k, forward(brain, seen)[:, :5])
            games, pressed, done = jax.vmap(step)(games, action, jax.random.split(k, worlds))
            return games, (seen, action, jax.vmap(see)(games), pressed, done)

        games, (seen, action, after, pressed, done) = jax.lax.scan(play, games, jax.random.split(key, moveseach))

        guess = jnp.concatenate([seen, jax.nn.one_hot(action, 5)], -1)
        error = ((forward(guesser, guess) - after) ** 2).sum(-1)
        if curious:
            reward = error / (error.std() + 1e-6)
        else:
            reward = jnp.zeros_like(error)
        reward = jax.lax.stop_gradient(reward)

        def guesserloss(g):
            return ((forward(g, guess) - after) ** 2).mean()
        change, guessermemory = guesseroptimizer.update(jax.grad(guesserloss)(guesser), guessermemory)
        guesser = optax.apply_updates(guesser, change)

        def brainloss(brain):
            out = forward(brain, seen)
            scores, value = jax.nn.log_softmax(out[..., :5]), out[..., 5]
            last = jax.lax.stop_gradient(forward(brain, after[-1])[:, 5])
            def back(total, moment):
                total = moment[0] + 0.97 * total * (1 - moment[1])
                return total, total
            _, returns = jax.lax.scan(back, last, (reward[::-1], done[::-1].astype(jnp.float32)))
            returns = returns[::-1]
            advantage = jax.lax.stop_gradient(returns - value)
            chosen = jnp.take_along_axis(scores, action[..., None], -1)[..., 0]
            spread = -(jnp.exp(scores) * scores).sum(-1).mean()
            return -(chosen * advantage).mean() + 0.5 * ((returns - value) ** 2).mean() - 0.01 * spread

        change, brainmemory = brainoptimizer.update(jax.grad(brainloss)(brain), brainmemory)
        brain = optax.apply_updates(brain, change)
        return brain, guesser, brainmemory, guessermemory, games, pressed.mean()

    tvtime = []
    for i in range(updates):
        key, k = jax.random.split(key)
        brain, guesser, brainmemory, guessermemory, games, share = update(brain, guesser, brainmemory, guessermemory, games, k)
        tvtime.append(float(share))
        if i % 500 == 0:
            print(i, round(float(share), 3))
    return tvtime

# run
if __name__ == "__main__":
    updates = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    plain = train(curious=False, updates=updates)
    curious = train(curious=True, updates=updates)
    plt.plot(plain, label="no curiosity")
    plt.plot(curious, label="curiosity")
    plt.ylabel("share of moves pressing the TV remote")
    plt.xlabel("update")
    plt.legend()
    plt.savefig("tv.png", dpi=150)
    print("plain:", sum(plain[-500:]) / 500)
    print("curious:", sum(curious[-500:]) / 500)
