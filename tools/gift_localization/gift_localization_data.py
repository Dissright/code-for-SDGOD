"""Read local VOC image dimensions without decoding full JPEGs during initialization."""
import os.path as osp
import xml.etree.ElementTree as ET

from PIL import Image

from mmdet.datasets.voc import SdgodDataset
from mmdet.registry import DATASETS


@DATASETS.register_module()
class GIFTLocalizationDataset(SdgodDataset):
    def parse_data_info(self, img_info):
        image_path = osp.join(self.sub_data_root, img_info['file_name'])
        xml_path = img_info['xml_path']
        codec = ET.parse(xml_path)
        size = codec.find('size')
        if size is None:
            with Image.open(image_path) as image:
                width, height = image.size
        else:
            width, height = int(size.findtext('width')), int(size.findtext('height'))
        return dict(img_path=image_path, img_id=img_info['img_id'], xml_path=xml_path,
                    width=width, height=height,
                    instances=self._parse_instance_info(codec, minus_one=True))
