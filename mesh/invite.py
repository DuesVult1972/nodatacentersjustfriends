"""Invite codes people can read out and type (2026-11-21, Butch: "why can't I just
go to nodatacentersjustfriends.com?").

A code is four friendly words and two digits, e.g. maple-otter-river-cloud-42:
256^4 * 100 = about 4e11 (39 bits). With the gate's lockouts (10 wrong tries per
address per 10 minutes, and a cap on wrong tries across the whole internet) that
is far out of guessing range, and it fits on a sticky note.
"""
from __future__ import annotations

import re
import secrets

WORDS = """
acorn amber anchor apple arrow aspen autumn badger bagel bamboo banjo barn basil beach beacon bean
bear beaver berry birch biscuit bison blossom blue bluff boat bonfire boot brook bubble buckle bunny
butter cabin cactus camel candle canoe canyon caramel cargo carrot castle cedar cello chalk cherry chess
chili cider cinder citrus clay clover cloud cobalt cocoa comet compass coral cotton cougar cove coyote
crane creek cricket crow cub cupcake daisy dawn delta denim desert dew dingo dolphin dove dragon drift
drum dune eagle echo elk ember fable falcon fawn feather fern fiddle field fig finch firefly fjord
flame flint fog forest fossil fox frost garden gecko geyser ginger glacier glade gnome goat gold
goose granite grape grove gull harbor hazel heron hickory hill honey horizon husky iris island ivy
jade jasper jelly juniper kayak kelp kettle kiwi koala lagoon lake lantern lark lava lemon lily
lime linen llama lotus lynx maple marble marsh meadow melon mesa mint moose moss moth mountain
mule nectar nest nutmeg oak oasis ocean olive onyx orbit orchid otter owl paddle panda pansy
parrot peach pebble pecan pepper pine pinto plum pond poppy prairie puffin pumpkin quail quartz quill
rabbit radish rain raven reed reef ridge river robin rocket rose ruby saddle sage salmon sandal
sequoia shell sierra silver sketch sky slate sparrow spruce squash star stone storm sunset swan tide
tiger timber toast topaz trail trout tulip tundra turtle valley velvet violet walnut walrus wave
whale willow wind wolf wren yak yarrow zebra zinnia acre bloom gravel hammock igloo nugget
""".split()
assert len(WORDS) == 256 and len(set(WORDS)) == 256, len(set(WORDS))


def new_code() -> str:
    return "-".join(secrets.choice(WORDS) for _ in range(4)) + "-" + f"{secrets.randbelow(100):02d}"


def normalize(raw: str) -> str:
    """What people actually type: any case, spaces or dots instead of dashes,
    stray spaces. Old random tokens pass through unchanged."""
    s = (raw or "").strip()
    if re.fullmatch(r"[A-Za-z]+([\s.\-_]+[A-Za-z]+){3}[\s.\-_]*\d{1,2}", s):
        parts = re.split(r"[\s.\-_]+", s.lower())
        return "-".join(parts[:4]) + "-" + parts[4].zfill(2)
    return s
