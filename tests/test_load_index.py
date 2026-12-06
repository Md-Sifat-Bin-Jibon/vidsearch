import json

import numpy as np
from PIL import Image

from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.registry import register_encoder, register_extractor


@register_encoder("fake_load_enc")
class FakeEncoder( Encoder):
    """ Offline Stand-in every frame maps to the same unit vector """

    def encode_images( self, images ):
        return np.ones(  (len(images), 2),  dtype="float32" ) / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones( ( len( texts), 2), dtype="float32") / np.sqrt(2)

@register_extractor("fake_load_frames")
class FakeExtractor(Extractor):
    """Offline stand-in: yield 3 tiny frames for any path, no video files needed"""
    def __init__( self, fps: float = 1.0 ):
            self.fps = fps

    def frames( self, path ):
        for i in range(3):
            yield i/ self.fps  , Image.new("RGB", (4,4) )


def _save_index(tmp_path):
    vs = VidSearch( encoder="fake_load_enc",  extractor="fake_load_frames", fps=2.0)
    vs.add_video("a.mp4", verbose=False)
    vs.save( str( tmp_path) )
    return str( tmp_path )


def test_load_index_can_add_more_videos( tmp_path ):
    vs = VidSearch.load( _save_index( tmp_path) )
    assert vs.extractor_name == "fake_load_frames"
    assert vs.extractor.fps == 2.0
    assert vs.add_video( "b.mp4", verbose=False ) ==  3
    assert len( vs.index.metas )  == 6


def test_load_old_config_without_extractor_uses_defaults( tmp_path):
    path = _save_index( tmp_path)
    cfg_file = tmp_path / "config.json"
    cfg = json.loads(cfg_file.read_text() )
    del cfg["extractor"] , cfg["fps"]
    cfg_file.write_text( json.dumps(cfg) )
    vs = VidSearch.load( path )
    assert vs.extractor_name == "fixed_fps"
    assert vs.fps == 1.0

