"""Golden Trellis v4 (V=2, L=18, Fix8+Rnd, guard-free) decode vectors.

Each vector is one seeded guard-free 4B-aligned little-endian block, uint8 fixed-point
scale byte (m_b = code & 63), and expected INT8 values verified by an independent
scalar bit-level decoder.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResearchVector:
    """One Trellis v4 block: layout, scale byte, bitstream, and expected INT8 values."""

    block_size: int
    block_bits: int
    scale_code: int
    bitstream_hex: str
    values_hex: str


RESEARCH_VECTORS = (
    ResearchVector(
        256,
        512,
        37,
        (
            "83b092869473ef4cb9f981fd51c81b95cc3fd9c991016c82ff1be078b358e40e5445965bf57c76bb"
            "41dc97a64069d463d7009ae3bfcc136e5aeb015293495d49"
        ),
        (
            "02ea0ef2d30f1612eb0332f1031cd70d0af6ffff28ea1f0b28fb0ef929fd15fd14f2ef071210020f"
            "100a05090adc12f0f3cd191efe14fa120613fcdffe29f92409f2d9fbfd09f9f7f5e9fe3bcaff0deb"
            "2d15e039fc042b0fed090325f607e42ae6e5fb05081401e90d00fffb2c0e11f413e818131beaeffa"
            "fede030bfa1efedd17fdf71814faef022a02eef4ee3301f30f10200c1c2a2df81b0e0020fdf70bdd"
            "facd1ff3fee10e1bf9fdf1e7f8fcff1adf1e02c81cf1d40d07fe2004f7e514122413d7e20fe2ec0c"
            "14f31e0c01170302fe1c2601ebf505e303f7ebfe1efa101bf9f90bf4ed14f9ef161dfcece513110e"
            "f4ff091121e4edfd312b051bfcebf3f2"
        ),
    ),
    ResearchVector(
        256,
        640,
        45,
        (
            "609a52f2680f30226218b9af91fbb11d315da51b43c83c347305b490057ca293915d73a79953a360"
            "b801b9328acd66f6a9cd7f8c259b45e28efb63b165880551f07278501aff1d63ed2bd8358a2268cb"
        ),
        (
            "15be0b18292d28db24d1ce04def205e1f6eaed23080ce124e62c0aee17f915f424e303291bd2f9f7"
            "fcf9071efc05eb06f4020601ffe0140ddcf504d815fcf8f50b20cce224fecccb17f2fecaf1e7ef2e"
            "ce10140fe4f51bb5c4e711102623171f032bf1012312f30feefccc0c34ddf6ea250ff9f8e6ed2a20"
            "fadff90af8f9ef06001b0901e1f310fb13fdf2fc03e1180538fff8f9dcdaf2c2df2ce7eef709f604"
            "d615fbd325c5fc1cea021def00e3efce210f1907e52203f9e3e8ee22f8e8c8fef61c0d0d0ffc0901"
            "19d4ffd1fb02160109cf031908fffdfe39e9e734f0e2ee2005ee12ff24e4e024eaf4e6f8f81506e2"
            "0a10fdf52e1bf2130a03f8f1fb1c08db"
        ),
    ),
    ResearchVector(
        256,
        768,
        52,
        (
            "589cddee2dedf2cddad23525054e3c30031c1afd47160ac34ade340b86b12be2e554c25f804daa01"
            "3e5f1f27cbc52b6bd7d4b7b38af0a1a5e83e4bfad0c2a8f9f1650c1f15adb0cffd30130e9e952037"
            "344abd5700314e2060a5c8569106e41f"
        ),
        (
            "2f0512fee418ea320ddb0500dad106fa13023417f6e6be24020a39fffc1511e81b17e20525f1def9"
            "29e5083eee13e11fc7182afbf40f0aeffecc08dd26c3e50d3cb712f1fa0108e3db2f230ddbd41ceb"
            "e5dbec37f5e6180e26231bee1ffbf1f7f10c03fd29c8d9de1713ed360e031819efd4fc15e20e281d"
            "ddeb28efd2cbe71ef829ed4dfc00eff5fa0d250114cb0416ebeedd09cbde211c2121111d0600e8f1"
            "041fc72bc107eadb2f26bf330fe9f332fded0c2af1031f2128fc0cf6e42600e90bebf4daca030cf5"
            "1f0433d4f1fa2108f7e2051a2d04fe2605d519d1ba193d1ce3d72027c9f14607d20af72303f9d2e3"
            "3826c1522906c2dd0104eef6ce0000f6"
        ),
    ),
    ResearchVector(
        256,
        896,
        63,
        (
            "2445ad0ee7790868be01d37b721cd95acb1ecad789f0a7c1b0b0aafe4f67c851895d20ebfb769aaf"
            "5ec781a39e0adef72eb89468559972b20e505efa8e583b98e7ba20ea46d3c2cc5f12dee70818547b"
            "ddde58fa93491dec99ec2318ead0dc74c55ff13cb5bcbc17961cbcef239287f5"
        ),
        (
            "03f3c8f1fac121445406f9051211121e14fcee1c12261921e711cddbf81bf838fe22f8eff0f7cdd7"
            "ecfc2918ede7d82f1703dcf94ace0528d7da0cdd07b0daca09ee09b9f0c9f0e8d1390e32ff16e804"
            "d6ead80ae1e10b3cf1240ef01520020d5b03dd0deec64adb3817ec1ed5c7f2015ee214ccc122041a"
            "f5210420d2e1ef0252ef16240b0ce9ed22ded029ffdf30f21e28f23bf1ffe21000c9b5b9053e2ee5"
            "f8e507deb4209aebe123030129cf131b14010332def0b4d3de04e02122f3490debffd8ef1a11d8fa"
            "c8083ddf261dea0b17dcb8284a1016e426090d0519f8df4a320ab2f1dd1001e718cc21e02933fb25"
            "21d2321b33310bdceff81c131f064220"
        ),
    ),
    ResearchVector(
        256,
        1024,
        29,
        (
            "a41a847f9bfe64593f9ae4a04cdb3c2c3d9d7dd72ec834fa6257afa21b72826b122af34efd126e45"
            "fd81f531694b1e8d1be400785aa3f4c2d2958066029604b9b899447684496765ce986fc15aa51b93"
            "4442574bb3017cc09a7b147fd6b5ce1721ed3f72a17ad379b746bcda91073e1b40d500df7a7fef1d"
            "178dcc7f9f74a65a"
        ),
        (
            "17e1da1900fbeef803ede7080c08ecdbfc07fa21fbfa00231904081bfa2102ebfcfde7fc0607160c"
            "15ee090fed1bf613050b0408021d19f51703edfc100d1ff810ef1f09fe0f261eeb080219ffff18f9"
            "15ff1cedf6f3f2e4e2ed04e9f8f7ff240df112ef08e1fd091de8fce511140a08fc051afb0b0af4f7"
            "1502eefd0313f3f601fcf703ed11fb0eefe3ffe2edf9f5e5f5f9fdf40300e70a13060ef5101518f1"
            "0c18ebe9e5f7fe03f9180cfcfb10fd1b0f00ecf112f7fbf809000def11061c12e709e801070805f3"
            "f0050af512fa030d06f5fc151bf305f2f0f809e3f2fbf80a09e8e5ffe1ea1303fdf7f20f01f4f9f2"
            "0de60d15ec070608ec0d0af6e6f3dae2"
        ),
    ),
    ResearchVector(
        256,
        1152,
        41,
        (
            "585b7dd6d98bf82b003220da30f5724a5059c93a7656b41030ea8fabce9e575e549eeb68fecc31ff"
            "35d13b6fe00a9e94f4327a1a4d9c270efe637c1dbeb3ec5f8c6fd4ddd5fe425157deea264d7bf3a0"
            "a7a2a51634bd4d90148dee4c3cb4bca63674e5aed344b0f7ce786facae5018e7514be598a16facbf"
            "52b26f7049b9815e23e1664baca9433f9ce3098cd68e8d45"
        ),
        (
            "fd061debf024131be8ebf0c409fdf5121d0113ecf7211d09d3f6020924f7f40c140ddff8f73ad3ea"
            "f715c8e7f81301f9f3e91906e9e71c2013e70d31f41bfc0c041b02fcd407e11f02182af2270cfd16"
            "1b38f01d1722f41bece81d1009ed1ad4ce17e1d7e9ffe1fef92b0c0ef0e3fd1316011ae3e71514dc"
            "f5ebf2d50d271c1b17f0e8f805fb06f7ccf2231bedf8f6ee0c1107cbe3e30f1cf6061c121fd5f32e"
            "04fe0fffee06eee6f8d0f109e4360a02f616fff4c304ddfc2fc2e0c9e5e0ede314fb14e8edf0fa17"
            "0beedfea0afd351ce4d9df021d1209071c1501e1e12cfddcfd0ef724eef22b18d717f4f0e80e17ff"
            "ed0dfcdefae7412903e8f62508ff1612"
        ),
    ),
    ResearchVector(
        128,
        576,
        55,
        (
            "21645100026be11ee2737cb8eff8a289b0a63f4b97d226df43e63ed93d7b18eec9fa13f63b8fb427f"
            "30596c863501cb1ce0f9d8f9cab3150ad78c2db47e47ea9180578d12af95138"
        ),
        (
            "edf8e11fe71502ddeed7dbf236baf11229e8fbf60ef50af4fa1b07e7f62dd815ece82fda3e18b804"
            "f117f10c1e03e52c39e4ef061e0ac115fa4509dec62504230d0f0405d5be1543592df50a0a10f705"
            "3bebcf1dccfeef2aff2ee5280af5de08e3d4e4dd3120e1f725e0f10ef3f90feb17f9ffe00b4cfb08"
            "1ee2b40209dcff11"
        ),
    ),
    ResearchVector(
        256,
        1408,
        19,
        (
            "8783b2db30b7acdfcf2cca5a1fb5c7bb7c4224d7726a40470db3c264e2718d9fcf2d1eea468cb836"
            "ad4cf887bcbbdacf2a15b1fe6c3498e3527a906729c40328afb0dbccfe9fd6cd7e481c00f9507e90"
            "f7789f74c3522da900f448b08d2ff54f810608b2bba4591716c8f9704ddb7ea8e235d205c9730475"
            "e26f2f12ff22f43d73ab9699ac1220fddd421d0c15702d94dc2d9c44d28ae4bac43e76970755d081"
            "d851e074856f3b50ae56bb3aeb7f74f6"
        ),
        (
            "09f5020e00010800f5fe0e16fe1305f502f3eff0f0090b0007ee091208fa000af40b050a06050200"
            "0103f403080d1104f7f90d10fc0301ef07fc11f6f909050702fefc0914020b090b0802000efff60d"
            "feff11ec07fd00ebfe0103f5e9f2f70dff0a0dffeff9f1f8f907fd15f1ecfd010a07f5ec05effef7"
            "f7f4f90f0900f00900edf5fcfc00f0020f0cf803f2fafce3f9faeafbf102fc0613fbfd0afb14f1fa"
            "01fff70e0f100304efff0803f5f800fd04f3fe05fcfb090cfd0707090205f905fdfb0200f20412fa"
            "00fbf4fcfe07f9f003e9fe0411f5f70502f3ec0cfb0d0df5010af7fd0103f710fb0df104f90f0a08"
            "0a15ff0afa00f2e4070afaf10a03fdf8"
        ),
    ),
    ResearchVector(
        256,
        1536,
        240,
        (
            "8f8651dfa7ceddecce7f4c5ee40442145049817fae9649f035621200caa2dba38b514a16addc690d"
            "23696dccef492163e1d2fa2d976c56bb2aad6d739d6bce54a9ba0617294ed37db44cf56d08959094"
            "fea463d6836cef69a00734a33c3e047ab87f7aef307379790848b224482c2e23ae27771557c0f7a0"
            "46031cc67afec0cfdc68eb7f2cd06a12b32f8fb6c469b0f981c6a283147d8938ecc1b97de145bcf9"
            "923120da74fc465449da2f91707d660777d328558854fd29e2d78297495745b5"
        ),
        (
            "0906e5f4f615272913ec0d0304f50b120ce4e8eae7e80f151208c8fefced18f9fc093409e7d418f7"
            "01082110dbf7edeefc00e40de7eee3d71a0bef25f8f2ee0fef2c1913e1090f0ce8d3fc1208f7e801"
            "fc130fc6e121ebdeee15e3fb223ae1d3f7f4fe1afcfb3b1db702f900eef811f729f508eb251b1aeb"
            "0ae2e4fcc7fd06131424320729edde23c1cf0806d1d209250afc25ed13fdfce513411ad1e40ddb0c"
            "ed180e1d0b03d9ee0505fc21e919ace9fd1cfed3f0f807020c00eb110f0fea080afa46f944f638fc"
            "20e5bf20e115de11ccf91509220f0216fce005f11cf9ca1621f91d0302f0ef29f72b0e0211cf0eef"
            "effcdcf30bdcfa0712e3f4d0c92a0826"
        ),
    ),
)
