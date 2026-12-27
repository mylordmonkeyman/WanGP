import unittest
import numpy as np
from shared.utils.ltx25_msr_roi import (crop_frames, compose_roi, stable_box,
                                        validate_box, _planes)


class TestROI(unittest.TestCase):
    def setUp(self):
        self.w, self.h = 832, 448
        self.box = (192,0,448,320)
        self.source = np.random.default_rng(20261226).integers(
            0, 256, (3,self.w*self.h*3//2), dtype=np.uint8)

    def test_geometry(self):
        crop = crop_frames(self.source,self.w,self.h,self.box)
        self.assertEqual(crop.shape,(3,448*320*3//2))
        for a,b,s in zip(_planes(self.source,self.w,self.h),_planes(crop,448,320),(1,2,2)):
            np.testing.assert_array_equal(b,a[:,:320//s,192//s:640//s])

    def test_identity(self):
        crop = crop_frames(self.source,self.w,self.h,self.box)
        np.testing.assert_array_equal(compose_roi(self.source,crop,self.w,self.h,self.box),self.source)

    def test_untouched_and_feather(self):
        source=np.zeros_like(self.source)
        refined=np.full((3,448*320*3//2),200,np.uint8)
        out=compose_roi(source,refined,self.w,self.h,self.box)
        for p,s in zip(_planes(out,self.w,self.h),(1,2,2)):
            self.assertFalse(p[:,:,:192//s].any())
            self.assertFalse(p[:,:,640//s:].any())
            self.assertFalse(p[:,320//s:,:].any())
            self.assertFalse(p[:,:,192//s].any())
            self.assertFalse(p[:,320//s-1,:].any())
            self.assertTrue((p[:,0,416//s]==200).all())
            self.assertTrue((p[:,0,224//s]==100).all())

    def test_box_guard(self):
        for b in ((191,0,448,320),(192,0,448,288),(192,0,416,320),(192,0,448,480),(0,0,832,448),(0,0,256,256)):
            with self.assertRaises(ValueError):
                validate_box(b,self.w,self.h)

    def test_envelope(self):
        boxes=[(300,36,56,80),(455,80,64,80),(390,40,64,80)]
        x,y,w,h=stable_box(boxes,self.w,self.h)
        self.assertEqual((w%64,h%64),(0,0))
        for a,b,c,d in boxes:
            self.assertTrue(x<=a and y<=b and x+w>=a+c and y+h>=b+d)
        self.assertIsNone(stable_box([(0,0,80,80),(740,320,80,80)],self.w,self.h))


if __name__ == "__main__":
    unittest.main()
