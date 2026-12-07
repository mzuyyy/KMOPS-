# FAT cuboids store the cylinder axis on Y: the equal dimensions are X and Z
# (master chef can 10.2 x 14.0 x 10.2 cm, and the same pattern for the soup can,
# tuna can, bowl, and marker). The paper's rotational_symm canonicalizes Z,
# which is a diameter on these models, so they use a Y-axis counterpart.
FAT_ROTATIONAL_Y = (
    "002_master_chef_can_16k",
    "005_tomato_soup_can_16k",
    "007_tuna_fish_can_16k",
    "024_bowl_16k",
    "040_large_marker_16k",
)


def get_symmetric_type(obj_name):
    if obj_name in ["centrifuge_tube", "screwdriver", "bottle", "cup",
                    "candle_holder", "glass", "little_bottle", "wine_glass"]:
        symmetric_type = "rotational_symm"
    elif obj_name in FAT_ROTATIONAL_Y:
        symmetric_type = "rotational_symm_y"
    elif obj_name in ["microplate", "tube_rack"]:
        symmetric_type = "two_fold_symm"
    elif obj_name in ["needle_nose_pliers", "side_cutters", "wire_stripper"]:
        symmetric_type = "mirror_symm"
    else:
        symmetric_type = "asymm"

    return symmetric_type


def get_flip_pairs(obj_name):
    if obj_name in ['hammer', "wrench", "pipette", "mug"]:
        flip_pairs = [[0, 4], [3, 7], [1, 5], [2, 6]]
    elif obj_name in ["sterile_tip_rack", "screwdriver", "centrifuge_tube",
                      "needle_nose_pliers", "side_cutters", "wire_stripper",
                      "bottle", "cup"]:
        flip_pairs = [[0, 3], [4, 7], [5, 6], [1, 2]]
    elif obj_name in ["microplate", "tube_rack"]:
        flip_pairs = [[0, 1], [2, 3], [4, 5], [6, 7]]
    else:
        flip_pairs = []

    return flip_pairs
