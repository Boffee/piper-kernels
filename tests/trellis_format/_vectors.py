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
        576,
        45,
        (
            "01195cd952ae68ac488aab6b31122ccafce847787a252f831ef18d78954d64e515ecc2fca28a96c7"
            "b8ce87988b17a3b02de0298e7135caf8e3e26022802a8acb58659485be4f2c75"
        ),
        (
            "d325dc2109fdf8d5fbf3fa05d226fbdef4e20e171616f00ffffef0d506f9f5eb11de07fa1cfce827"
            "29afe6080f031610eeef0bdffa040b2841fe11f620101e1a0c0c010303ffff0bd20e09fb1feedc1a"
            "161104fbe83108132d0907222514ec151e05ecf7f02b00f3fd223202e718e5ef25090311090af5f8"
            "08200dfc02f9f8feffeaf124f90c08fee400f40e090c120bcf0a07e2e8db0efefbfe04c2fe16ef18"
            "0af1d4e7fa0a0204cc18e009f2011118e6f9e40405eb1df4f8e805110102eebf27f4fdf7e9e73118"
            "0af010d302f3090c11ee1cfaf8fb10f40fdef7070e09f4f8ef1f0ecf02d61417162815fa07f51ef2"
            "2e23e71eeb111c041f1b38e416fb04ea"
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
        1120,
        41,
        (
            "6a6236394c027555b5105f998dae13023185355f4dc46bce0e6a23fa5493f37aa7b426a605e11d4e"
            "e344592ac1adf810061137842674c27b5bbfd882955e75a724276a9dba972c355450dfaf8a79e86b"
            "c56e76b61d722eaa26e7a05adb1abdb19f017836492e2cdaada73a8ab82c35b6c46bcbd84d29b16c"
            "67a6b1a4b15a2b196606e0bdcb7178eb67fab421"
        ),
        (
            "e50122c9e0ed0bfb070809f826000bdae1cf0c3a05d6eaf7032817f7fee4f92c1a19040df4f1e0e6"
            "e104ecdbc3f5cc0e240ee0f6d7f81424e923ee10082d3df7f22be8fc1eecf30d14f43702ebfb1bde"
            "fb26fe0b05171fca1304110f120418fae90908340aedf8102e02c5f0191916dec60ee0e80ee41a01"
            "0d0817fb10f400f726ecd6fb1ee40ef5ef11eaf5faf10fe0f529f3e01e0c2810f9fa22e6f4dddd17"
            "e22215f4fafcf4d70210f9230a03f7050c1800e904f10ee822f8ee0bcffbe4f6270231e2cd05fb17"
            "0fd31ec911f305e6121123e806030bd5e2f31702ee0feb190c0ced3001f10019df31121703262a01"
            "03d92afd1312f11ce917e81d05e7dff8"
        ),
    ),
    ResearchVector(
        224,
        992,
        55,
        (
            "f9d3e975a3af6347d879702f5bce868274c8cc78141ba89a45ee5b601b34e016f23899b7c223072d"
            "b08723b47f741a554e43809f5ed863ab2cea71b9eb27a023d60a1e5b0d1eb89e1e21f6f5823687db"
            "b44ec45ed28098695f6758f8d95d958264e5a21a12f170b1177d6e6e6dbe8160250c05c2b3e41a84"
            "ae9e1639"
        ),
        (
            "efea1f1528e2f315edec1cebf9f8f20a1c06430b25d60a362d2020fcf5121b3ed8041221e50be7f4"
            "f0f50d26e21f2b393300270ec5041d1cd4e918e21e0c270d0801f619c9e209f8170920f8dc1eec1f"
            "131d12091b17260fbae0ccca08f7f51cff37c3f3032be3dd15391be0313bdb07f029c1580614d928"
            "dad1ebf116fe0f3402fcf608e4dbbf00e121e8e0f9ddf914fa21073300fff700dbd0edf6baf7e8fe"
            "d9120f1b18341c26364b46f7c7efe8ff0b060ed8ebb213fefae421e50a0cfe0615f6cd141ecedbf6"
            "04de25d723111a341f233022f3362e0f440c50f614220fc7"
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
