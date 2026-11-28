'''
Controls:
    Left mouse button (on the cart) - grab the cart and drag it
    R                               - reset the pendulum to uprgith position
    Space                           - pause / unpause
    Esc or close the window         - quit
'''

import numpy as np
import pygame

from interface.doublependulum import DoublePendulum, DEFAULT_PENDULUM_PARAMS, DT


# ---------- Settings ----------
WIDTH, HEIGHT = 1200, 600
FPS = 50 # Frames drawn per second
STEPS_PER_FRAME = round(1 / (FPS * DT)) # Physics steps per frame, so the sim runs in real time
PIXELS_PER_METER = 800 # Scaling
TRACK_Y = HEIGHT // 2 # Screen height of the rail the cart sits on
CART_WIDTH, CART_HEIGHT = 80, 30 # Cart size in pixels
SPHERE_RADIUS = 10 # Pendulum sphere size in pixels
MOUSE_FORCE_STRENGHT = 1000 # Proportionality constant for the force the mouse applies to the cart

# These are RGB values
BACKGROUND = (220, 219, 216)
TRACK_COLOR = (0, 0, 0)
CART_COLOR = (127, 127, 124)
CART_GRABBED_COLOR = (191, 190, 187)
ROD_COLOR = (30, 30, 30)
SPHERE_COLOR = (71, 70, 69)
TEXT_COLOR = (60, 60, 60)


### Mouse force on cart ###
def cart_force_from_mouse(mouse_x, mouse_vx, pendulum):
    '''
    Applies a dampened spring force that moves the cart in the direction of the mouse.

    Args:
        mouse_vx (float): Mouse velocity along the track.

    Returns:
        float: Force F on the cart.
    '''

    # Calculate dampening constant needed for critical dampening
    M = pendulum.m_0 + pendulum.m_1 + pendulum.m_2
    CRITICAL_DAMPENING_CONST = 2 * np.sqrt(M * MOUSE_FORCE_STRENGHT)

    return - MOUSE_FORCE_STRENGHT * (pendulum.x_0 - mouse_x) - CRITICAL_DAMPENING_CONST * pendulum.state_vector[3]


### Coordinate conversions ###
def world_to_screen(x, y):
    '''
    Converts a point in meters (y pointing up, origin on the track at screen centre) to pixel coordinates.

    Args:
        x (float): Horizontal position in meters.
        y (float): Vertical position in meters.

    Returns:
        tuple[int, int]: Pixel coordinates (screen_x, screen_y).
    '''
    screen_x = WIDTH / 2 + x * PIXELS_PER_METER
    screen_y = TRACK_Y - y * PIXELS_PER_METER   # screen y points down in pygame, so flip the sign...
    return int(screen_x), int(screen_y)


def screen_to_world_x(screen_x):
    '''
    Converts a horizontal pixel position to meters along the track.'

    Args:
        screen_x (int): Horizontal pixel position.
    Returns:
        float: Horizontal position in meters.
    '''
    return (screen_x - WIDTH / 2) / PIXELS_PER_METER


### Drawing ###
def cart_rectangle(pendulum):
    '''
    Draws the cart's rectangle on screen, centred on the cart's position.
    '''
    cart_x, cart_y = world_to_screen(pendulum.x_0, 0)
    rect = pygame.Rect(0, 0, CART_WIDTH, CART_HEIGHT)
    rect.center = (cart_x, cart_y)
    return rect


def draw(screen, font, pendulum, dragging, paused):
    '''
    Main drawing function, draws everything onto the screen.

    Args:
        screen (pygame.Surface): The surface to draw on.
        font (pygame.font.Font): Font for text.
        pendulum (DoublePendulum): The pendulum to draw.
        dragging (bool): Whether the cart is being dragged by the mouse.
        paused (bool): Whether the simulation is paused.
    '''
    screen.fill(BACKGROUND)

    # Track
    pygame.draw.line(screen, TRACK_COLOR, (0, TRACK_Y), (WIDTH, TRACK_Y), 3)

    # Positions of the cart and the two bobs
    pendulum.compute_cartesian_coordinates()
    cart = world_to_screen(pendulum.x_0, pendulum.y_0)
    bob_1 = world_to_screen(pendulum.x_1, pendulum.y_1)
    bob_2 = world_to_screen(pendulum.x_2, pendulum.y_2)

    # Line from the cart to the mouse while dragging
    if dragging:
        mouse_x, _ = pygame.mouse.get_pos()
        pygame.draw.line(screen, CART_GRABBED_COLOR, cart, (mouse_x, TRACK_Y), 2)

    # Cart
    cart_color = CART_GRABBED_COLOR if dragging else CART_COLOR
    pygame.draw.rect(screen, cart_color, cart_rectangle(pendulum), border_radius=4)

    # Rods and bobs
    pygame.draw.line(screen, ROD_COLOR, cart, bob_1, 3)
    pygame.draw.line(screen, ROD_COLOR, bob_1, bob_2, 3)
    pygame.draw.circle(screen, SPHERE_COLOR, bob_1, SPHERE_RADIUS)
    pygame.draw.circle(screen, SPHERE_COLOR, bob_2, SPHERE_RADIUS)

    # Help text
    help_text = "Drag the cart with the mouse   R: reset   Space: pause   Esc: quit"
    if paused:
        help_text = "PAUSED   " + help_text
    screen.blit(font.render(help_text, True, TEXT_COLOR), (10, 10))

    pygame.display.flip()


### Main gameplay loop ###
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Double pendulum on a cart")
    font = pygame.font.SysFont(None, 24)
    clock = pygame.time.Clock()

    pendulum = DoublePendulum(DEFAULT_PENDULUM_PARAMS)
    dragging = False
    paused = False
    running = True

    mouse_x_prev = None
    mouse_x = None
    mouse_vx = 0

    while running:
        frame_DeltaT = clock.tick(FPS) / 1000 # Time since last frame in seconds
        # 1. Handle input
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    pendulum = DoublePendulum(DEFAULT_PENDULUM_PARAMS)
                    dragging = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused

            # Check to see if the mouse is dragging the cart
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if cart_rectangle(pendulum).collidepoint(event.pos):
                    dragging = True

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False

        # 2. Update mouse x position and velocity
        mouse_x_prev = mouse_x # Mouse position in previous frame
        mouse_x = screen_to_world_x(pygame.mouse.get_pos()[0]) # Current mouse position

        if mouse_x_prev is not None:
            mouse_vx = (mouse_x - mouse_x_prev) / frame_DeltaT

        # 2. Advance the physics by one frame's worth of time
        if not paused:
            for _ in range(STEPS_PER_FRAME):
                if dragging:
                    F = cart_force_from_mouse(mouse_x, mouse_vx, pendulum)
                else:
                    F = 0.0
                pendulum.update_state_vector(F)

        # 3. Draw
        draw(screen, font, pendulum, dragging, paused)
        clock.tick(FPS)

        # 4. Stop the game if the pendulum moves past the screen
        pendulum_x = world_to_screen(pendulum.x_0, 0)[0]
        if (pendulum_x > WIDTH) or (pendulum_x < 0):
            break

    pygame.quit()


if __name__ == "__main__":

    main()
