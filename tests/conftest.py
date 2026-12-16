import matplotlib

# Render off screen: show() would otherwise open windows and block on an
# interactive backend, such as macOS's.
matplotlib.use("Agg")
