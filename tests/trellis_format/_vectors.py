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
            "ddf1e9f71d0b160e0ffbe81e2704fcf90a31fef30320faf4def9e90cde141504ef0def0eecf5021f"
            "eaf005dce5feed11170df4fbfe16f9ec060afb1dfd15f8f309e8fe18210b1deef5e8fd14140ce809"
            "e31605012111e11412ff0202f6f5080f0b0dfbe8e3fe26140df5ff1ce216ebe7edf0f3e5d0161424"
            "fdee280ffaeffedcf11df7e6ca2614e5dfe913ebed3901f2e90ad50ad2e6e30af5f524e0fd020bf6"
            "f9f0d4defe0ce9f71efe161e1de2ff0f290f020bf7fd1e0806fbfaf9f7ddef23da132108eaf9ec11"
            "ef13f8e8011903fffef200030f01041f03fd0f01f90debedd4000bf512eff90415e9fc070a0cebeb"
            "191009ffd7101107e6fe2a21d60df211"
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
            "e7020a15fc0cced1f70028cd0b02d81ff60fecf108ec3b16e5e7dcf4ea21e7e2f60b03f8eee8f8f6"
            "2920da0afc31eaecf40906cfff2113f536de04dce71825fedd09f8e6c9cd25fbe9ebfefb1df41cfc"
            "27e1bae11012eeadf1e4e3daf8f817f202d91e1af6e1f2fcedec2603d90723d3cbcc25eee610fd08"
            "fa15261ff7fcef082def08ff0ef110c81312f12702f6ebf9ddf9f8fe0908f2170cd814e7f723f6f1"
            "03d8fb14f8ea28f81619f014ff20efdaf4e3ec1612ebd6050ff41b20f8fbf521f6fe0ce50f0509ea"
            "ec072bfcfa22e9fd36ec02c207ccfdefdef6143bf02e1b20041e11f6c9f20c0feae913f6250f06ef"
            "dc0efde8d4f4f20f0901f7ebfb0208f3"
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
            "c7fa120017e91dfc0dea04df0ee906f512efff1cf6c226fd02d2d111fc3edd131bd9160cf10312f0"
            "f5d6d3ecee0f150e2ecef637f4460908321607f9f2e0180108f2dddf2dfe08380fdbef2d0f1fe723"
            "19ca20fe29fce317f122e608eb0624fef0e8ce1cf5240d241600210e0e0fe404ee39fc1a160ec0f9"
            "1015f4f605291bf0f72f21fa300fef01c535f1b8e0eecffb1f0511d83320ecf2ed20dcfed1071c31"
            "031a2ee628fee915c718271fdb04f317fc0cd82a2528eafff3df0be61738fff0d6dc28fb320e0c0f"
            "eabacb38f11aec26f6210412c407fd1c0404e5e521d9d5e3e3dcecf6302311e206eff7e703f539e6"
            "d009282af4c1f609cc12eef201b500ef"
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
            "03e645fdf9e9e200d54cf9e712f012021319ee08d3b618e226e30c0df8f8f81ebee7f72d2ff14af4"
            "2b1eea122c15170f17cc1be10bf705c916c40be80727190c08f70903ef01ef1a4efece25fedce7e7"
            "d635d814e0e50a06f01ecf2d151a40fe1bc5dc05ed2fcb47f8e3ecf213f931fee0e6d5f700f604f8"
            "343104161017af3bd4c098260bc3e9fee2fd0e31fefbb1f7debdf2f530e320c80016330a04c8af30"
            "f8d645d4311018e820dac416ea0dd4e314ed02e9dd5a3200dd2a1ed3e3decb102a1b560bdb1317f2"
            "0712fd13e62be911d7fb36efcb3dd61325e70cfb191fdffbf2b72fd51c22010bd9fde211e9163954"
            "210bf2f2f40bcc11ef15dd0adf3d03d9"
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
            "fa1414e800e3ee0b022603e4ef02ec0719dbfa1bfa12e300fc05ebf2fa0302f518000405e80bf808"
            "f805ec0f0a0f12020516e6fb02f3df10faf90aef10f9e4fed60ae5dde107090308f202121cffde06"
            "dbe3ff01f6190fe2ff0721f8f7f4ff03f0eaf5f2eaf8e002e226dff5f4f30aecfce4fcf4eedc11ff"
            "f8f20bfc03f4100b010c14f8ed20fb0c0b08e2040afdf50211111afe1ffb210df6f4f1fff3e7fb09"
            "ef13070d1ff6fef3f91e0ce7faf81915f2e809fe12e8fa0709fff001f416e2f604fe05ffeaf605ed"
            "0d16ed13f5de03fc0612fcf2feefe80ef0ef08f00ffcf811ebfc01201b0af6071aeb0e0d1d0ef80c"
            "f00cf01d0907e92308f1ed090208f609"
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
            "d4fcf4ebefd913fd111f19290808f5fcf40bea08f7fb1cff25fe2b27d111f4f5ea3e080df71725fe"
            "20d7f0ed20ea01ff1b18f0fd3adf1cdfe9170d031c04252103e1d80e26f8321102ef0105d5dffdfb"
            "f21b18ce171f1df81504f4e8e0ec1ad81f1e0afae9f809fcf90d0c141810d4d515e0f00410df1338"
            "1e0c1be60ce3f2f7eef03a0c0508dd21f5ecfae9150f1ff1e20406f135220ffcf60ff3f7f6ff1c10"
            "04ec0f0b160e170af8f5f1e8350209cc1fcbff3c142005d3051b09150ee7ed01ebdd141eed0afa10"
            "e22407e409e7e30c36ef310cf4120904f20b00dc32fefdf3fd15f71eedf201060008f41b11f4ed29"
            "1600fc2efaffef0adae9f601de06ed08"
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
            "ece618251d11010024f012fafefef1eff11731f844d8d3ee311f06c5f5090fbeecc3f8f907ecef28"
            "270ff1f41ee21c02cbceefd3e7e92f04f9e5d2013311ccd80c09cdf90b0515dfebf22cfa09e8f637"
            "cde23d1d39c5ef13fe2de4f309f115d119111a07f91e1725edf4f100f321a1d61707ff100b3bfbf8"
            "1dd921fad1f0ffef"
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
            "f618020200fff50508f1fb0bfefb050cef1102f3160c0a05f409f612f4fd130c19fb04fd060c02fa"
            "14131afe07f8fef30a05fa03fcfceef8f4e9eb0c0cf005f8020afcf401f4f810f80c01f4fb05090b"
            "feeefe06f4fdff06fe1203ff0f020a07ffffe70a010104fbf8fffd0604fdfd0ff7f7f5fb0413feee"
            "f702f914f61703f9001108fb0e0d02fbfc020bfe05f80ff3f907100403f3fcf7fffcfc0cfbf104ec"
            "ee0409efe90403f402fb07f1070b000604fbfe05fcf4f6091010070702050cf5fcfb02f9040bff01"
            "000406f9fe07f9ebf0fa11feeb1509ff02f6fe1afb04fae801f90a010104f7050eef04060cfa09f3"
            "0a02fffa0d1005f70704fa0df710fc19"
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
            "08f9152c2638c62c120e0cf90413da0b0b3c18f317c10ef112eb28defbe418e8fc1bd31016e417f5"
            "01dff1f90afc1deffbff14211704e2f7eaf01e0af7f2eeebeef5e9e411f2df29e805fbf9080b1800"
            "fb3bde4f11f21a0b1ddbe2eff2e64104f7d1fd16fcf0dbbe17d5f8f6ed201135f8ed07daf5e0e9e4"
            "0a1a4400270a06ec140301eef9de0d0e20d70807011ad92d0af1f4dde30bfbfae20b1a1a13e90bfc"
            "edc50e37da0b08c60524fc17e9160b06fd01fee3f010d746dbe61bd8df00ea12d9cfe60ae4d5d7bd"
            "ef0f1ef210180ecb2cd4e4ecf1120215fc4304e8ec062923c101edc702e7ef3727e90e07e10e0def"
            "1fe30bfa0bdcc9f4e2d4231029f608fe"
        ),
    ),
)
