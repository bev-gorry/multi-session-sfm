from pathlib import Path

EVAL_POINTS_DIR = Path(__file__).resolve().parent / "reprojection"  # annotations, independent of the working directory

plotting_parameters = {
    'font_scale': 3,
    'fig_width': 14,
    'fig_height': 14,
    'linewidth': 8,
    'markersize': 14,
    'myblue': (0.415686275, 0.698039216, 0.831372549),
    'myorange': (1, 0.6, 0.2),
    'myyellow': (1, 0.706, 0),
    'mygreen': (0.443137255, 0.749019608, 0.431372549),
    'myred': (0.91372549, 0.282352941, 0.28627451),
    'mypurple': (0.678431373, 0.443137255, 0.709803922),
    'mygrey': (0.6, 0.6, 0.6),
    'mypink': (0.8902, 0.4667, 0.7608)
}
