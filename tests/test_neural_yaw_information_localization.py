"""Image displacement units, observability and oracle projection safeguards."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_information_localization_v01.py'
SPEC=importlib.util.spec_from_file_location('information_probe',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np;cv2=MODULE.cv2


class InformationLocalizationTests(unittest.TestCase):
    def test_two_frame_image_shift_is_converted_to_pixels_per_frame(self):
        rng=np.random.default_rng(31)
        image=cv2.GaussianBlur(rng.uniform(0,255,(48,160)).astype('uint8'),(0,0),1.)
        shifted=cv2.warpAffine(image,np.array([[1,0,.4],[0,1,0]],dtype='f4'),(160,48),borderMode=cv2.BORDER_REFLECT_101)
        for estimator in [MODULE.lk_flow,MODULE.image_gradient_flow]:
            flow,mask=estimator(image,shifted)
            self.assertGreaterEqual(int(mask.sum()),24)
            self.assertLess(float(np.median(np.linalg.norm(flow[mask]-[.2,0],axis=1))),.05)

    def test_flat_images_do_not_count_as_observable_motion(self):
        image=np.full((48,160),127,dtype='uint8')
        for estimator in [MODULE.lk_flow,MODULE.image_gradient_flow]:
            _,mask=estimator(image,image)
            self.assertFalse(MODULE.enough(mask))

    def test_oracle_translation_scale_and_sign(self):
        poses=[dict(angle_deg=0.,position_x_m=.12*i*.104) for i in range(96)]
        flow=MODULE.oracle_field(dict(layout='plane6'),poses,30)
        np.testing.assert_allclose(flow,np.tile([-MODULE.FX*.12*.104/6,0.],(32,1)),atol=1e-10)

    def test_support_must_cover_spatial_rows_and_columns(self):
        self.assertTrue(MODULE.enough(np.ones(32,dtype=bool)))
        mask=np.zeros(32,dtype=bool);mask[:12]=True
        self.assertFalse(MODULE.enough(mask))


if __name__=='__main__':unittest.main()
