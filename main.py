import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.widgets import Button
import random
import json

class NewtonFractal():
    #The initializing function, duhhhh
    def __init__(self, resolution: int, iterations: int, roots: np.array, colors: np.array, bounds: np.array, algorithm: str, has_gradient: bool):
        self.resolution = resolution
        self.iterations = iterations
        self.roots = roots
        self.colors = colors
        self.bounds = bounds
        self.algorithm = algorithm
        self.has_gradient = has_gradient

    # Methods for generating stuff
    def equation(self, x: np.array) -> np.array: # The equation that generates the fractal
        outVal = 1
        for root in self.roots:
            outVal *= (x - root)
        return outVal
    def scaleMap(self, map: np.array) -> np.array: # adjusts the map to fit the bounds
        for a in range(self.resolution):
            for b in range(self.resolution):
                map[self.resolution-b-1, a] = a + b*1j
        map = np.real(map) * ((self.bounds[1, 0] - self.bounds[0, 0]) / (self.resolution - 1)) + np.imag(map) * ((self.bounds[1, 1] - self.bounds[0, 1]) / (self.resolution - 1)) * 1j # scaling
        map += self.bounds[0, 0] + self.bounds[0, 1] * 1j # translating
        return map
    def derivative(self, x: np.array) -> np.array: # returns the derivative of the equation
        h = 1e-8
        return (self.equation(x+h) - self.equation(x)) / h
    def updateGradient(self, grad_iters: np.array, x: np.array, curr_iter: int) -> np.array: # keeps track of how long it takes each pixel to get close to a root in grad_iters
        THRESHOLD = .01
        dist = np.zeros(list(x.shape) + [self.roots.size])
        for i in range(self.roots.shape[0]):
            dist[:, :, i] = np.abs(x - self.roots[i])
        dist = np.min(dist[:, :], axis=2)
        grad_iters = ((grad_iters == -1) * (dist <= THRESHOLD)) * curr_iter + (1 - (grad_iters == -1) * (dist <= THRESHOLD)) * grad_iters # i did some cool digital logic with math here, so it only updates when a pixel first goes within the threshold
        return grad_iters

    # Root-finding algorithms
    def newton(self, x: np.array) -> np.array: # Newton's root-finding algorithm
        grad_iters = np.full(x.shape, -1, dtype=int)
        outVal = x
        for i in range(self.iterations):
            outVal = outVal - self.equation(outVal) / self.derivative(outVal)
            if(self.has_gradient):
                grad_iters = self.updateGradient(grad_iters, outVal, i)
        return outVal, grad_iters
    def voronoi(self, x: np.array) -> np.array: # Yes this does basically nothing lol, the Voronoi pattern works by just choosing the closest point, so no algorithm is really needed.
        grad_iters = np.full(x.shape, -1, dtype=int)
        grad_iters = self.updateGradient(grad_iters, x, i)
        return x, grad_iters
    def secant(self, x: np.array) -> np.array: # Secant root-finding algorithm
        grad_iters = np.full(x.shape, -1, dtype=int)
        temp = np.copy(x)
        for i in range(self.iterations):
            x_old = np.copy(temp)
            if i == 0:
                x_old -= .1
            x -= self.equation(x) * (x - x_old) / (self.equation(x) - self.equation(x_old))
            if(self.has_gradient):
                grad_iters = self.updateGradient(grad_iters, x, i)
        return x, grad_iters

    # Color-y stuff
    def rootToColor(self, x: np.array): # converts the approached values into a color
        dist = np.zeros(list(x.shape) + [self.roots.size])
        for i in range(self.roots.shape[0]):
            dist[:, :, i] = np.abs(x - self.roots[i])

        closest = np.argmin(dist[:, :], axis=2)
        return self.colors[closest]
    def applyGradient(self, colorArr: np.array, grad_iters: np.array) -> np.array: # scales the brightness based on grad_iters
        hsv_array = mcolors.rgb_to_hsv(colorArr / 255.0)
        hsv_array[:, :, 2] = np.clip(4 * grad_iters / self.iterations, 0, 1)
        final_image = (mcolors.hsv_to_rgb(hsv_array) * 255).astype(int)
        return final_image
    def render(self, ax, fig): # actually updates the matplotlib graph
        print("Rendering Graph...")
        plane = np.zeros((self.resolution, self.resolution), dtype=complex)
        plane = self.scaleMap(plane)
        grad_iters = None
        if self.algorithm == 'newton':
            plane, grad_iters = self.newton(plane)
        if self.algorithm == 'voronoi':
            plane, grad_iters = self.voronoi(plane)
        if self.algorithm == 'secant':
            plane, grad_iters = self.secant(plane)
        colorArr = self.rootToColor(plane)
        if(self.has_gradient):
            colorArr = self.applyGradient(colorArr, grad_iters)
        ax.imshow(colorArr)
        fig.canvas.draw_idle()

    # Save/load methods
    def saveJSON(self):
        with open('savedParams.json', 'w') as f:
            savedroots = []
            for root in self.roots:
                savedroots.append([np.real(root), np.imag(root)])
            params = {
                'roots': list(savedroots),
                'colors': self.colors.tolist(),
                'bounds': self.bounds.tolist(),
                'algorithm': self.algorithm,
                'gradient': self.has_gradient
            }
            json.dump(params, f)
            print("Saved!")
    def loadJSON(self, ax, fig):
        with open('savedParams.json', 'r') as f:
            params = json.load(f)
            savedroots = []
            for root in params['roots']:
                savedroots.append(root[0] + root[1]*1j)

            self.roots = np.array(savedroots)
            self.colors = np.array(params['colors'])
            self.bounds = np.array(params['bounds'])
            self.algorithm = params['algorithm']
            self.has_gradient = params['gradient']
            self.render(ax, fig)
            print("Loaded!")

# FUNCTIONS THAT THE INTERACTIVE STUFF USES
def on_click(event, newton, bound1):
    if not (event.xdata and event.ydata):
        return
    if event.inaxes != ax:
        return

    x = event.xdata * (newton.bounds[1, 0] - newton.bounds[0, 0]) / (newton.resolution - 1) + newton.bounds[0, 0]
    y = (newton.resolution-event.ydata-1) * (newton.bounds[1, 1] - newton.bounds[0, 1]) / (newton.resolution - 1) + newton.bounds[0, 1]
    bound2 = [x, y]
    if bound1[0] is None:
        bound1[0] = x
        bound1[1] = y
        fig.canvas.draw_idle()
    else:
        newton.bounds = np.array([
            [min(bound1[0], bound2[0]), min(bound1[1], bound2[1])],
            [max(bound1[0], bound2[0]), max(bound1[1], bound2[1])]
        ])
        bound1[0] = None
        bound1[1] = None
        newton.render(ax, fig)
def on_press(event, newton):
    if event.key == 's':
        newton.saveJSON()
    if event.key == 'l':
        newton.loadJSON(ax, fig)
def resetZoom(event, newton, reset):
    newton.bounds = np.array(reset)
    newton.render(ax, fig)
def zoomOut(event, newton):
    center = [np.sum(newton.bounds[:, 0]) / 2, np.sum(newton.bounds[:, 1]) / 2]
    newton.bounds[:, 0] = 2 * newton.bounds[:, 0] - center[0]
    newton.bounds[:, 1] = 2 * newton.bounds[:, 1] - center[1]
    newton.render(ax, fig)
def changeAlg(event, newton, new_alg):
    newton.algorithm = new_alg
    newton.render(ax, fig)
def toggleGrad(event, newton):
    newton.has_gradient = not newton.has_gradient
    newton.render(ax, fig)

if __name__ == "__main__":
    RESOLUTION = 500
    ITERATIONS = 50
    ROOTS = np.zeros(0, dtype=complex)
    for i in range(6):
        ROOTS = np.append(ROOTS, random.random() + random.random() * 1j)
    COLORS = np.array([
        [0, 192, 179],
        [16, 16, 16],
        [0, 255, 255],
        [64, 0, 128],
        [0, 0, 128],
        [128, 0, 204]
    ])
    BOUNDS = np.array([
        [0, 0], 
        [1, 1]
    ], dtype=float)
    ALGORITHM = 'newton'
    HAS_GRADIENT = True
    newton = NewtonFractal(
        RESOLUTION,
        ITERATIONS,
        ROOTS,
        COLORS,
        BOUNDS,
        ALGORITHM,
        HAS_GRADIENT
    )

    # I NEEDED SOME "GLOBAL" VARIABLES (i never directly called them inside a function like you told me not to in a previous assignment) (This was done before the json stuff)
    bound1 = [None, None] # stores the first point for bounds
    initialbounds = BOUNDS # used for resetting zoom

    # MATPLOTLIB STUFF
    fig, ax = plt.subplots()
    newton.render(ax, fig)
    plt.axis('off')
    plt.title("Click on 2 spots to zoom in.\nPress S to save, L to load.")
    fig.canvas.mpl_disconnect(fig.canvas.manager.key_press_handler_id)
    plt.connect('button_press_event', lambda event: on_click(event, newton, bound1))
    plt.connect('key_press_event', lambda event: on_press(event, newton))

    ax_reset = fig.add_axes((0.7, 0, 0.1, 0.075))
    ax_out = fig.add_axes((0.81, 0, 0.1, 0.075))
    ax_newton = fig.add_axes((0.1, 0.6, 0.1, 0.075))
    ax_secant = fig.add_axes((0.1, 0.5, 0.1, 0.075))
    ax_fixed = fig.add_axes((0.1, 0.4, 0.1, 0.075))
    ax_grad = fig.add_axes((0.1, 0.2, 0.1, 0.075))

    reset = Button(ax_reset, 'Reset Zoom')
    out = Button(ax_out, 'Zoom Out')
    newton_button = Button(ax_newton, 'Newton')
    secant_button = Button(ax_secant, 'Secant')
    voronoi_button = Button(ax_fixed, 'Voronoi')
    gradient_button = Button(ax_grad, 'Gradient Toggle')

    reset.on_clicked(lambda event: resetZoom(event, newton, initialbounds))
    out.on_clicked(lambda event: zoomOut(event, newton))
    newton_button.on_clicked(lambda event: changeAlg(event, newton, 'newton'))
    voronoi_button.on_clicked(lambda event: changeAlg(event, newton, 'voronoi'))
    secant_button.on_clicked(lambda event: changeAlg(event, newton, 'secant'))
    gradient_button.on_clicked(lambda event: toggleGrad(event, newton))

    plt.show()
