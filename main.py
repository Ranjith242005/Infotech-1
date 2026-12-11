
class Robot:
    def __init__(self):
        self.x = 0
        self.y = 0
        self.direction = "NORTH"
        self.has_object = False

    def move_forward(self):
        if self.direction == "NORTH":
            self.y += 1
        elif self.direction == "SOUTH":
            self.y -= 1
        elif self.direction == "EAST":
            self.x += 1
        elif self.direction == "WEST":
            self.x -= 1

    def turn_left(self):
        directions = ["NORTH", "WEST", "SOUTH", "EAST"]
        self.direction = directions[
            (directions.index(self.direction) + 1) % 4
        ]

    def turn_right(self):
        directions = ["NORTH", "EAST", "SOUTH", "WEST"]
        self.direction = directions[
            (directions.index(self.direction) + 1) % 4
        ]

    def pick_object(self):
        self.has_object = True

    def status(self):
        print("\n--- WORLD FORGE ROBOT STATUS ---")
        print("Position:", self.x, self.y)
        print("Direction:", self.direction)
        print("Object picked:", self.has_object)


robot = Robot()

actions = {
    "MOVE_FORWARD": robot.move_forward,
    "TURN_LEFT": robot.turn_left,
    "TURN_RIGHT": robot.turn_right,
    "PICK_OBJECT": robot.pick_object
}

print("Welcome to WorldForge!")

while True:
    print("\nAvailable Actions:")
    for action in actions:
        print("-", action)

    command = input("\nEnter robot action (EXIT to stop): ").upper()

    if command == "EXIT":
        break

    if command in actions:
        actions[command]()
        robot.status()
    else:
        print("Invalid action. Try again.")

print("\nWorldForge simulation ended.")
