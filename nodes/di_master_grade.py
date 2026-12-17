"""BABUL DI Master Grade ComfyUI V3 node."""

# SPDX-License-Identifier: MIT

import base64
import math
import zlib
from typing import Any, Optional, Union

import torch

from comfy_api.latest import io

from .common import (
    CATEGORY_IMAGE,
    _DI_COEFF_CACHE,
    _EPS,
    _HIGHLIGHT_KNEE,
    _MAX_WB_CACHE,
    _NORM_EPS,
    _OKLAB_MATRIX_CACHE,
    _REC709_B,
    _REC709_G,
    _REC709_R,
    _SIGMA_EPS,
    _STD_EPS,
    _WB_MATRIX_CACHE,
    _linear_to_srgb,
    _lru_get,
    _lru_put,
    _prepare_image_mask,
    _soft_shoulder,
    _srgb_to_linear,
    _validate_exec_ranges,
    _validate_widget_ranges,
    log,
)

_CCT_MIN = 1667.0
_CCT_MAX = 25000.0
_WB_REF_CCT = 6500.0
_WB_DST_CCT_MIN = 2000.0
_WB_DST_CCT_MAX = 24000.0
_WB_MIRED_WARM_SLOPE = 1.10
_WB_MIRED_COOL_SLOPE = 0.85
_WB_TINT_DUV_MAX = 0.035
_WB_TINT_FINITE_DIFF_K = 50.0
_WB_LUM_RATIO_MIN = 0.50
_WB_LUM_RATIO_MAX = 2.00

_OKLAB_SAT_POS_GAIN = 0.85
_OKLAB_CHROMA_NORM_POS = 0.26
_OKLAB_CHROMA_POW = 1.40
_OKLAB_CHROMA_NORM_NEG = 0.28
_OKLAB_VIB_POS_GAIN = 1.15
_OKLAB_VIB_NEG_GAIN = 0.65
_OKLAB_SHADOW_MIN_L = 0.05
_OKLAB_SHADOW_SPAN_L = 0.12
_OKLAB_SKIN_HUE_RAD = 0.78
_OKLAB_SKIN_HUE_SIGMA = 0.40
_OKLAB_SKIN_C_MIN = 0.01
_OKLAB_SKIN_C_RISE = 0.03
_OKLAB_SKIN_C_MAX = 0.20
_OKLAB_SKIN_C_FALL = 0.07
_OKLAB_TOTAL_SCALE_MAX = 3.00

# Closed-form 3D Chebyshev polynomial coefficients distilled from BABUL-DI-Master-Grade-v1.cube.
_DI_CHEBYSHEV_DEGREE = 8
_DI_CHEBYSHEV_B85 = "c-jq?X(Lwc8bFa`h)Rh_AyY^x!@jSrNQw%jkSK+eC`u~Lh(aV$hER$kM20-~wV#Sgi9{qSg_6n`5^usee_?%CYaJ34Fu9p8VB$YA$%JvA$~Twv;`I9kO>FkZK~nW9guFz)OXN>DB-cgXnrrcewH{)h;W2t<(;jS>ouD6AxX?#he8`}8>F+(_&>Eo6h9pIiz@PicxLg<t#;+hNZzmF2-$0(GhyZ_y&iD$?)LQPRGRyKy?!f6fTVpEdzzsVcrqUsL#`U?e7&*F&G?Qe0m2)fzSuDrCyI;AoQX%dPGmDAY{vViKsbh*<GpMEOHu$vd3De#DhD_fjz%CPVAX6rCiBq~GrWS_7k7;S#oiq=A)^Y*X>4qfhyI+T|t=mV$s_%f531?in#FHB<mLWO&J&gq{_G7o_2^iDU<~K+;!0ehLI?(9L^&HK{fyMhV%9zsSx@ANwuZzAbNP@U+iZpE}$7>&b3#A1`>;nHp*5k=@)~g_&#{3H5ye>T9;@7xP!Gvh^{ci{VY{>!0yd;WkH;s%%znP(7eG6IctYSPWoQ6(ElwoyJ8Rzlr9C+^*<V{fxK}+FaG;DIk&5D6kefvDR>&G2>e1izgSUAS}>$Mv64Gw_Vz;bq$mKFQVAcK8fI3IM|3$S~hId}Y3HSe9=0UQdI<tL_8K)TF+oE#j>)-IDE0_<xNGnByg6<$Np)mNd=XfgM<ewZXgxG?rLv9x;CRCGywOJ{%4K{)AvA18mrB?U5E)|FsLJNFvabWTAJ=R<^@vWWetnZ?>xu7k80z>|LyPwvb~pz=0f=zHyWPE0up{)q`=scR_YM5n^Cob9AnGzh-<dg39?d$6-w82#4Gfm!3lWUYWcUHmGDe9i4OdbfQQ*`dA>71ZUqzUT9ClD9m#CX2(j*L5fm9fIvW7eSO^;PzY#s4X@i%l*sXV~HO64_=@ruXoVm)GG35o+!=^?_hR+9ES6dLJp*b;wGIi%({0GEH&<uNqPS<=f%#V)Ur*uwcMA6Tvo!tL(%APHj(z!bfaOcASjs^k?2x4X3=vcxVkS4U+?NA|H{OO{=)@O+dT`#J`00w>lU1|CXrTnO2P>ThFRIX8W%svq8W>2+3%VqRNgNY?LtJ14(3=JjxG_TFEo~c+svCZW6DbE5W5nCy^^R<fhdhKJ!RBj%^<4JD0zE86vF*h5c9YTRB_sAT>R)OxfQ*D`uRu!zqgtm%vuK>qn~lBOa#sO)D4E-Y4oF>E4I*B?5UYp5heVFi!X5JZyfIe=alvmvFb_2!)xuhbp>6}J~`Dm)&CZ$iOPYpnx%Z^ln@v^YoMyf8@Xbo={VIv3fDL-#NaiyBrh`rTX(t>%SGZOIp!PlR8^NPc>0{jm)%67zIQM)0yVI^wiV9!1{+5Y+~CHyKjcD}tFg-ljo5^vI=EK!0RMeIAMgE{54ZZSa{p!+(k9<3;?*n8mlYW)Nm0n7W$Y}nP)!53UJNY}j6KaBpW92$=r+^8VvgA6d5vkE)=&0%OR}4}Ca(H&9xJ?vF}_&gPA`?ULCOsa;{z3MK<{u6w`e$!UvDu)hTdp%wGtQjyG0@}OV1W&?;C<1_1X9+GYu9<n}GI~2s)e^3ypRUAiv=N`LrXS`C}BoQ-Ai6)bvEr&_i+9;!#a%4`*>!K`#8`{1NnTDQDAz)Huz!0<15RW?v5%8p9MF6wDkz1vyK0{;!ox=ByQ1>@Lf%xV`}|#W=&Zqf0qE{|mf1t%u3@76Gp9<T98SVF$SD|4!{^Y0Fv@GV{}YYA(EowYEzk(`>wO&&)#79@5NFgSmV!I)`(;`36iXwsF-~bvV*l0hOVrjgJLY&|)?Zn@;^=h2PcF4*z|)P`sS;PE%$2H{WI+E(+oN&u=BKl6+~yqHTC`M;!CV#v8U=+y?Dw2gte>Q_#*)WqmDGSTCmxUKD>7+kD|F`C_t>8>f@``mQM$7W|dYXc6H*I(LGW9h^l@tsiE$#0^sC!R@&JjIi<Tca!jf)+F*mJB~V4%HydLGy3%J3htG&7FFJAL??gn$Kgv6w3N3CC)Wyab&_-7ySD@D5}pX6<Eo%&S`CS_Gg&)_OmeO_8vVsgxUhR4$x+D)UhCmrZeHO9^8M{z(v)5S$3I4(P^>d8-Ogv{u8*J&{<A^(emEO;L=+7|r{P*_NzVM8I63cX4r|!`q{UDZ?~3207V2_jx_$*2+u8{?wwXe%-CDZVj1MC#9YMExCcGGkCFcgd;rg8$AZEgor>M4#3tkz`+gE>vc&JRH8uqhs)UyO?yxrJ+2Iq;+U2Sl6ddez1JVpm1ZsVfG3^Z>3!8@;h7Z1EpN7s$ps9V4bln;!-sCI3VYu!NP|7?XD^Oj&kMIp&JUJV`xhj?3H0d6n(hxlwWbi_ZQ{jc@7oVB;fCz;)}r^SbhusTC6ehILV_kO}x4VJU3IRi_T;&~S%7Z}f~?So(b*_{9OyHN2q9&fuWWm}XbxG42vvU`UoJ4InOn>M%|_AD{uR7@&qik2w2m+G=F<R`(GgbZG=@mmt?BFt0i*hII8F2mhTb<DSix5y*M2I}fP+1S%UlH2M<xr006xsP`?keQxktf|Z<_T<ka&|H_xRt&6Ur&?Q(;j|{MKl?d8h%bP04PkDyM4sIr5<<7cOX1<Ed$C9+k{(b{U=1omAf$H8C_FO^d}e>(nbqjh(Ro2MD_b7F8C*u|-II-X4@PreOulnZ4JI3xnoQ-K-_Kz8uAjzVC9BRlKAjBz9hBwocrVEM*S*6})zaLi-3vIcEMsWx+s8TkjeuR;L)szV1ip(Ksa4?-qdUP<S*aHejBdvda#ig<uvG^9XHOUNK5bmZ^64X3_@od7N4weDz+|wjU&UE3ZNykfYfj2N1)I`W@_BtfjNayX<BB6wxMR|PKw%o8C5NW7x;f(9N~zZ%nWDkXsrd{g2mjKmJ6^%t$`v%J?=NFhCjr7gc9Y(?67(gnxG71L8_c}S#x+ZFKNnLRI~4%MMk>ZFtLKudlZ3gxIm_7vE2KH|<Aj+0s^Bi{3c}nYPkDdl&cdYa?XdOJcV?e&2DE0L!$ogzL8`kPce~LXh|dNrT6+Z-_j|MZqDsl)FhkB(@g9mlOXAwY3b_ZnHgJbdbpU%>3r<JO=Z;|;@a2__S43@ryqrszS$K`zy5lW&m@Dv3Onb;l)qF<72W!zn(u`AHt;SBbwI(WwBgAIYW0aMXgqi&nxN4RIU9=(`pDoXTqdm*nO^;*o!p}>*r_ZDCdZ!yV>KMz3WCb8Qs7MQSr*SbL#r<)Vg}r^x*r}D5!L0lq7Ps7F@9*%Y8xI+hPB_Nx)c=m_d_=LL<Q#W-LY6(mT_f+*#vm>tgNE;Lrm`nRA+OI8vNi9(+4>PEO4|>)@0^L1Ss8C$J|BbkEaFany~;g3uMP?q9#GHeTHH`yI_iDk$crvtc29>2+<2&k3UdP3yMlK~XjU~{-I0Yu52U$aD=8e5zQ8HvTNB@cSQxsn8imW!aXj)JDE_pBrj6TSAY}n7bGsM}B6)@*aaZ7dlQv%4*-Vez@TM(x>fHDN4(5FuA^DoBsQmRkes=ys^yiAO-$mnL(&PD%nIFckj5LSVksIi&xg4kdT}CpiQb7M+9c;a@fD5oWUveZ(%xL;+d)8dEoJjvZ#NA0;g5!w^q*2HcEO$%634c-e)(kN1<5JL0R%S9pJ4v@{5PF)2(8Ug-to$y0a4uCR7hPH2zCI7S&LWMd{rg0+!{oT}*2Q3>*G4z3=ChZ>U%{FN5AL|wE3`kkl-Fpi#Zvc1@c3hm`%|RYw8vwlu44_Hk;%Z<RzuX`as=4dvqULA70l(H(rdQM;Xh*m+(E>67Y|3kDrqIC9GDFYC+lKiaVeX1PKjIL$Kx`!deGtxpG;An$`1Zegp<4+I`vB*+pAbdqmL-S?Aj$<&xA2#<xi#7E6gzFZd=KEe=~Bv-x$XmnhEbg5-5urbLt`faD^X)W)?r-v*0dFKAKEp+7cPQRS=q9AHb`Dfoxv$O<1YK=Ugy^-RfIP#g&_3*5wQ?Y=bC7Bn<&$Tfm8^=8_332P)h;2cxfzkjJy4>4tqFP*u(nBi~CU7x#ZP)L%Hl(<~Q&k76y@cf5qeIVYl7*;IJ)vW;W9Gw_1PHE7o@;=NpJfhzf#?1ineY=y;bRI;CjH%Jc8EAlihsutzXw@f8Y>L+NEj1qVBLlX&3@*|HlE5KLvA3b(5ll~a%0dIF1@c8Tm*>$xfp<M-k$JxUsuXi{obDnaduZhqqaqjfpOzv`+0oygTjjq}~4aeg3kpC)_by_11={5pf_R9Ov?`*=XZRIfI<u;Db#qu<dvS_>TD>^R7<bD1BUq7F74*q%jK-c|?q-Bo<yv|D?Q7`twTix@-IOQjNYtVzFRs}9HO_<(GD5Zy-rg9CbdpS5W2&W1aSzdlTKKNq}6%Rw%gX<G`8P}%c+444sE{ZcW)7_2FJykduoeA4!$e~oKJollMqs{MIiDUU);{M1Frv99UKWyBHJV=rqfk!Y%)tR^EfHdoLDVZKxmWrL~!ibGZC=u9z2X8&Zah)p2_qzkiHp)1ZRS9G1j_ig|bNcn31!*gp!k(=7!N@LA#$N)$oPtU;u@KP55D?-*Jp*y{&LyL`C->;iU*n{C=P`P$)gCsguOWRpdD!Fi8d9&dz(VWGXli^PJ>)i{%PT%sUEj#*1#BVzMrJ{4#t+iPTMUCeQn0{Mj%|7Vi_TkbRorv&3mp7iM9##&rYigz@<zhM$Y$&oW4CKAYQ?XHa3?89GFFDf9kLu>+?dq)yoJc`m(kE(h&07T5bVA~_efL9H++IuZbV_KK^UwJNJ5VJ0TP#-pf~mfn*Q5~+HnnZ+d@}Z>Z(EI-+iZl-y-pm9U&^g9I5w{!BQ)2u3jsi5qWnMWGfwbf95YlA+;;`ZM7lU;+#VEH;8llmi<NVB@6_=)nc2Q=d$&Mj!c*Bdzh*^ihJjWL1u0$I-b}7v9gnS-~S2YyO1%uJ!cAjSbPt<cjQuqT`S1s)$_6C;wS7k3qr+{9yt9^7u<X6#cVXb$({Oj9W=dG<K)LSMET<^_V><Onp3rwZF@NhQ_h~En;+@2GbNgd%hi=QyzmMut#}m6-W&o?`=?kUe;$0iXTrP=NA&(M3mx|^#74JhGRGvBm7AhT+oo!8E^j7r#;h&TPM-^YfjV&FXayZ|vSV!mFN58jxj1wA4DM%)8RXyJf;qBfD8|_1?|?db_S1i07ycVg{-`9sp0&eLsz$j~3wV+dMn%HP>7TQA$@8ibCb^@T_8lIkW}}IauWQBni+{o18S1S4upDYytFUupC!x*1#hCC|gf(3|lZ*ZvMfyiZ=#t1!$mb41(0Dc7cT$Cmc4(tKWjiVojU@cGBpVU-f|qh^4Caqn;WJWXD99J4R^KzY%}tf~n3s$dSCSy#)PmmpvW*RQTgnP`1j5)IQTBD?PeXrl8cu~paP9TeF}eR76lMHE!At7UXRpt!)A~$?AGwu$4jZRtEftKgUI+?H*bv2KNDqoPg2ulqRLge_(fqNS=CAT1jWQcy!-+sH$vuk<-QEMIB?IAv({+5Pu?Nj$egf#`;hml&WXLTzF?$t;h}dDfm>+J#X%N|KMvtr)L?z96FiETt+Wz&@{-H-?k8Kahs1HD~E=jP+wZ)V#+EBG$kRFMCg7$hV7@q=hIIu&Sme#0nZ-s4nK@Y{*l#kKSm6CyRU7L8zqg}w>>?wY{Cqu5)9D)?7G(6#8MkXbSV6sOHSuFb+w+Rf>%4$n+BDL^4FOBzR<9aw#SOj0prjhL8g(VilgGS3^eL%qdKK*lB2zU8}(<XzB@N2g<os*u5Q`d$=P)$@x=i~dl>y;v4e64^iFP9_ratgS|<R@rJW<$E|A*^w}PIc7glxT6Mu>HOaH?mt8uQlE@OmmN6mYvB&^@LQkZa<0&Puwxetqg}N1-Rspg`ofEJ>{mIfM;TlVQjiTJ?-tu)<vDefBD7K)G7#6dlzHvId#xHCdFyZiG<$IM+sm5Cmrh!LWQ@I_$B!}{Jkzm+G8YWucI6Op0yZ{e@bBNT|FW6f*ki?={OyZdkUGGnn+W1I>yI*!Gx|c435pC8|;^I<w-Yz3HVGZcDI4|=DRS#nnL2H2B^xaMV%G98B5+eJYH-BRradr6)Hs<$bK|xG9hg{639ZwV<>p)8+eu3u+lsWxR6{2KPR+6sM(9N6fA(84>nw6iZ^}?3uaVJ8&G918@5j@gPW`K(W}D+3VxL{OVi(j4j&o!z`6KRD;J_qZl&u{2z;fpaqR(DqE@hwo;<Vxw%1F8sjwr{y)y@6{{Mz))xL0F-jBO`WDB_E)Wf2U)7kLuNJz?xh2MIqtj*0hs-UMtC2|zWw8Q0?ZoU++&&tQgD_e=Z{UQih*+co$GGK3YCmF~NfH^15qMd#M4g0(STTZTEr@k(x^7CU+Rb7U9MLMJ0lXSF`dkhg85%~Og613FBL!Ge!yeO20u9gJy-SZ#SkJw9A2X4U5|2x)JR*b#vkV$XI%mX=JAvhnkfV})=4&kb{%<1=2Vcvr0WOi>p{X!<Ab5#~5C*3Ay9|PIXzT&uEClOZopC#q<cEH1=MfiTh0w{Z2L%uE?!L4;J^x{xG4Hn9$deI(GBPdsrH*kw~Y?x1uf4oC?bwxtl9uc%!D++gyUk28BOG#C?0`Zerg+1MyIqA}~7=1gG8_W>^hk$JQr)>~ctaM?|gf3uPMibZ*0f`uTfq~x@&+&<yINhf@8Qd3Lzy^;{^4DIL*`yhaZp*eY|9W0fhi8FU7_}P`e;A-n{bI84w<dNzxKtu*ehv1Oex{{<b`W$!fK9ltj|(v>CTqH^;YFMlkGTD!pNEXN<vW|<?}R(ECA13t9&f-ujspb$W`J#=0*<c@faSZypi?EB;jh0+axL%Dn1K$;)pye?ZVvzN><uWNC5WTvHqpTornok63HrV>LnEIAaz&^J4nM4i+KaZ_!=Xx4OW<IzL>4L)4x-MqMO>Vw6O=uV#M-Efc(G0&_gR0XNn8PxUQ$Gtkty)wtPj~*6^loF&EaQa6|4$Y#YwiO2y5|*EKb)YIpOz-Qt1%MQn*4+)=h`lP8qo5cMvD-WiViNJEl8ODm6ccY8}nP$NS#Eb(hOL4|8>vYn_c-9vTwH-U7sYm%?JXZ076uG;UpSD>LGqOW%v`WK0}4qnPAOp2GuaAfw87CDV*vJ=Z|XUs~hQYgtrmt~59Ipg&YCxIs3!hk;<@Hqal>rl0mXvnE&Pa+1r{nd|C5=+XOPtc2zgcwu)Mm0}G@^j;70RO30#Y*V904E6AixjNdLYg2(KVKhr)f_~s~@$B?dB{j5xdi)5-p@TOub>cVuvgiW@tiDq+V0nvtd)|SqTWz2TuE3sXL3nZe8?jOjhdJZkczUrW98K(?uOAi?<@uAC*&j7vbm4w7xKWub5qm_vlN@=D!=dz+;4jR1Gn*<uZ6Mv&8(GCPReJDgFC)@(qD08ak=sqz)1kBHxZctz5XhTB^yR<O_hM%uY2$NprXJwiSyA3B$vk=`U=);wUgD-1Y1Fss7P!AigN5gJ!n9#;GIGv?sB3@YJ=Ju=I$A`ezuaaj>J(}F@{6bxxD4zI3Q>00jhuU%2De7{0=d^i8V}`=D3cmkrs@lGHB`~}Ogvh>KY{ip&glE<D^1h8NCE_2GGp<M5b`pQYMfDIhW_4yTAQOx{;7-Pz03gpu)ZGtOsONU>?P=dPCxAVnM8Sf5iUly5R{*agW9)XaJpj%eV&(LmaiiFv}-rjXqdyi((%Ffay8UmToBtH?ZJ)tu8d#4D%s^AhA0$A=gvqa0h$zkOvqx~nkbTd%?aF3O~aP>E2wKLLu^!(*?4z9LX)bAV}~cRWR)J=@+hWE|2R(-#9{BmUL4*UO#OJ$bV18wUarSgxbmZoM7QbCdqv9F@-UQme{*Gqx`okstbz2nc|&D%D7_T8fmt7}2eU#dQ2qZy@<=X@yKQrx2sYQ_jAut6{Lm_PhO0Dt=vEF(D(+&Nz%3s4Y%kM#ypqaW>e77zB`8oINLH%8Fv_YC=8juvfJK2A@1%+kBV@Z0mDLhy+On@CYRnsJW7DbdvOdtR-As2{{UagorC{UaICRRsO6>-15M%V21~oNwI@^WqiT~i!fn>6oSqFnhr{LoYQqVD9hqeFUf)cLRiPV9nl7|vuq)}M_tqk7b0@-bF!&(X__FY0l2@Cu-)<%DM7SPOCD{PavLs}XdiGS*M(tQw!TTl`2rX&l)mt2^r`Q_B;O)d3UE=H%6&&7W_<IIN-Czul#<*+fv7>)-GlJ@d`SRpHoALi`h4cRzDk<oGjujiqX%_tQMjUdl=jun4PIFGCUxe$l*z2xwrZ6NaP4lVO~K;$IVV3KqzovnzpMQ0puXmZd!5lvGd4;`j!L2uk`BCjaQhQ9JfyY(tebmk_=KIa4bKinenCcV_)v^rLK9A&N+jT4sElDt>bF;e9`<~h%U^X7Y~;yP2<edQX~d-pIg$A;;=u=U_DyP%|dY>*b1Zh*PgHYC650ZjGCp#Q0L(kel56ufqs(HK5U%s+AHbia?zY$zgMSKcS8Yjof;eMnl3%E-fmqgefV1}U-?CyaF|J_(w^Q)4eMs!iu%wURJqbjab7<3^xwUPf-8y+-;SUSJk#!}K@n;Z^n}lD4XlIkNvhCfRfm81KJCauS4b`v);2i6!SK?`S7g*~~ZO#Yym}NhY(_Bat~R)5er<n-A$$1I*fjTqavi3*6IIW0#8p`qciy_kDA?i1|+R)Vd1HkdXm33peuilr{V0VLH>PZwk4(Vk~M0kY^7>a9>#v8vM&8ukD}GJvZ;8aobYZ9x(;1E@v=`%0=X32c;L~J&C2RA}B3gO((tvA~WzC-ONO2VP6Ioik9<?dKN)#>??S#d=V!bAEX=E`K;f;C9u445f)q#M1wj@T=6HJ-hOiiliyLY=Kl=M>!k3|)`K8@?VnM9<9X~}^oG`iO^1DtN-*t6Kj{~5BG;!Sf=FmPt<nx6S5;cjO4pWLT`d8TZ`&Atp%{2=*M`cjELi81hc?Sk(~yPNv1HCodNfi3W1m-(>0*zFhvGd(Jire_vzKCQ*#>fE*9qKa;RWTLLS&N1?GoAC>3B}c2Ae)mM#kI^^dzc4W!VW{&F_<N<aZK`F0H3_@>%rWU^ocW_fykNzVx*5HD=<sG1-!%Wc2lzH2Hf>9C9@cam~jBB25RWspU^{{q;72Q!?o~jU|{S7S5F4>|+8Ve6X`L3~#!HbEn(~s9xX;w7zi_tcQizm|YsIQfvhK{rY?imT0D3Mfa$_<SZ(-!-syn+edR|Zy{fIh>`U(GH{^pIdPG)d|)e+4&>2OI`+tc%;+=)j~&@mF?9_c5KQGw?3hJuqtuw3-br-9eJ#@6xs0rv+si1lb{fq&)66@Ne2tX7To1{?uO7%`+-FMsbTD4z0JU5qhF7&;5V_OTNKkk#28&GMja(B072P}JT=ah4;d3%%Dw@EIOF!rvdWz<{P6thqd$eSED5)IU0M-G?B=byyLEq=^q<L*V32c8#K_&>R?RMfr{SS26-iz2DnF{IdeBSNJ8|lUyd^$TOn|KDs!5uj%(5o|{+}RaydqFO(XgkR8NpFb)T&0(Nhj@2;*CS)~n{@ua9mYea;Hr@hI>uk6!4sG1m1rky*m8sJH0r|tOvRz|lQHe8)**kDgNXON0peFTg)KVD!0Byj^tW0Uaq*GBMsFut^e7ak6a_#Ly+MT&7&^8oi1?80Ozf=?oY=XP=Q`2Lv@gjv>Ke$WO?8Js$7?EX-BC)`u#cHX(G7&HtRzR)EQQ|mX2`l$N>Zvfm9z}X<F=du`m?HrC`ui~kU;_1eqw+$|H@`Ex6EKX!aSMzTikfwvnI$b=jSEyZv`mydEmYLn~ZbbeK>s;KuGXBIT9}e*G1++>u(_t7=46~lf%jE7q+DKZzbByQ=??pG7=yz07nw?NpZ+8@;&1PD2bHPn8)RY0g|7{57k)4G`gJ0ZVjd*qmHEQh7EJEG#s1XjgW=H8f1i-fOos>QKLQyU(QKDxBG6qLOla4erCgUXnrO-rfJNsll}1JYd=vOyvC$N&Sr&_-_x@``ndE;DI*qHOvT@{Q5lU-)Oo2Z#Qf1AAFQ1q**1=P2H#-X1Xz@Au46vD`j09)_aLjSfek_;_@VedjxOwFew}n69<{pcZl%36W_>WNzqElBvV8L(@%03K```fnXFo)@G%vv;`@UjdvH+B9MxI)uKkxABAo}%23Yom=Kic@@F;iysv?MQZ8WG;32^TKAf{&da8`3FHKN|ah=d5D<rjdn#M%i@ks+pX)@i)Tp4@2guMIcujOIH_$mY~pk-1{M!Myo|qW!M7x3LZ4iCYpHZ7t=*ySw>U3+8DV{8aQ}n%qV=!lI)osL)-?%dGIKeYELo%j&`GQ=W}?qTZ|M1UxbSEyRbg)2d&?pLp_tEK=IQ|{I~Q5J+oOGBwzDrQtlpl&)<POY3kt>mzd+w%wD4ik-xO+oB*k6_)hU~C!rukg&s#T1)D<2{{RkYrx*"  # noqa: E501
_DI_CHEBYSHEV_CHUNK_PIXELS = 32768


class BabulDIMasterGrade(io.ComfyNode):
    """Bradford LMS chromatic adaptation + perceptual OKLab vibrance, saturation & DI Master Grade."""

    _D65_XY = (0.3127, 0.3290)
    _PARAM_RANGES = (
        ("temperature", -100.0, 100.0),
        ("tint", -100.0, 100.0),
        ("vibrance", -100.0, 100.0),
        ("saturation", -100.0, 100.0),
        ("skin_protection", 0.0, 1.0),
        ("preserve_luminance", 0.0, 1.0),
        ("highlight_protection", 0.0, 1.0),
    )

    _SRGB_TO_XYZ = (
        (0.4124564, 0.3575761, 0.1804375),
        (0.2126729, 0.7151522, 0.0721750),
        (0.0193339, 0.1191920, 0.9503041),
    )
    _BRADFORD = (
        (0.8951000, 0.2664000, -0.1614000),
        (-0.7502000, 1.7135000, 0.0367000),
        (0.0389000, -0.0685000, 1.0296000),
    )
    _LIN_TO_OKLMS = (
        (0.4122214708, 0.5363325363, 0.0514459929),
        (0.2119034982, 0.6806995451, 0.1073969566),
        (0.0883024619, 0.2817188376, 0.6299787005),
    )
    _OKLMS_TO_LIN = (
        (4.0767416621, -3.3077115913, 0.2309699292),
        (-1.2684380046, 2.6097574011, -0.3413193965),
        (-0.0041960863, -0.7034186147, 1.7076147010),
    )
    _OKLMS_TO_LAB = (
        (0.2104542553, 0.7936177850, -0.0040720468),
        (1.9779984951, -2.4285922050, 0.4505937099),
        (0.0259040371, 0.7827717662, -0.8086757660),
    )
    _LAB_TO_OKLMS = (
        (1.0000000000, 0.3963377774, 0.2158037573),
        (1.0000000000, -0.1055613458, -0.0638541728),
        (1.0000000000, -0.0894841775, -1.2914855480),
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL DI Master Grade."""
        return io.Schema(
            node_id="BabulDIMasterGrade",
            display_name="BABUL DI Master Grade",
            category=CATEGORY_IMAGE,
            description=(
                "Bradford LMS chromatic adaptation + perceptual OKLab vibrance & saturation with "
                "Gaussian skin-tone protection, chroma-compressing gamut mapping, and built-in "
                "analytical DI Master Grade v1 color transform. Connect after VAE Decode."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Float.Input(
                    "temperature", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip=(
                        "Mired-linear color temperature relative to D65 "
                        "(-100 = cool blue daylight, +100 = warm golden tungsten, 0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "tint", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip=(
                        "Perpendicular CIE 1960 Duv tint "
                        "(-100 = green, +100 = magenta, 0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "vibrance", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip=(
                        "OKLab low-chroma priority vibrance with shadow noise guard and "
                        "skin-tone protection (0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "saturation", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip=(
                        "Perceptual OKLab saturation with gamut mapping "
                        "(-100 = perceptual B&W, 0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "skin_protection", default=0.75, min=0.00, max=1.00, step=0.05,
                    tooltip=(
                        "Attenuates positive vibrance boost across natural human skin hues "
                        "in OKLab space."
                    ),
                ),
                io.Float.Input(
                    "preserve_luminance", default=0.75, min=0.00, max=1.00, step=0.05,
                    tooltip=(
                        "Preserves original Rec.709 linear luminance during chromatic "
                        "adaptation."
                    ),
                ),
                io.Float.Input(
                    "highlight_protection", default=0.80, min=0.00, max=1.00, step=0.05,
                    tooltip=(
                        "Soft shoulder above 0.85 linear that rolls chromatic-adaptation "
                        "overshoot into [0, 1] instead of hard-clipping (0 = hard clip; neutral "
                        "white shifts only when temperature/tint != 0)."
                    ),
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip=(
                        "Optional mask to apply color grading selectively "
                        "(white=1.0 affected, black=0.0 preserved)."
                    ),
                ),
                io.Boolean.Input(
                    "invert_mask", default=False, optional=True,
                    tooltip="Invert the connected mask (shown only while a mask is connected).",
                ),
                io.Boolean.Input(
                    "di_master_grade", default=False, optional=True,
                    tooltip=(
                        "Applies the analytical 3D Chebyshev polynomial model distilled from "
                        "BABUL-DI-Master-Grade-v1 directly in GPU math (no .cube file needed)."
                    ),
                ),
                io.Boolean.Input(
                    "bypass", default=False, optional=True,
                    tooltip=(
                        "Internal node bypass: passes the input image through unchanged "
                        "without turning the node transparent pink."
                    ),
                ),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def validate_inputs(cls, **kwargs: Any) -> Union[bool, str]:
        """Validate numeric ranges before queuing."""
        return _validate_widget_ranges(cls._PARAM_RANGES, kwargs)

    @classmethod
    def _get_di_chebyshev_coeffs(cls, device: torch.device) -> Optional[torch.Tensor]:
        """Decode and cache the (D+1, D+1, D+1, 3) Chebyshev coefficient tensor on device."""
        if not _DI_CHEBYSHEV_B85:
            return None
        key = str(device)
        cached = _lru_get(_DI_COEFF_CACHE, key)
        if cached is not None:
            return cached

        n = _DI_CHEBYSHEV_DEGREE + 1
        raw = bytearray(zlib.decompress(base64.b85decode(_DI_CHEBYSHEV_B85)))
        tensor = (
            torch.frombuffer(raw, dtype=torch.float32)
            .reshape(n, n, n, 3)
            .clone()
            .to(device=device, dtype=torch.float32)
        )
        _lru_put(_DI_COEFF_CACHE, key, tensor, _MAX_WB_CACHE)
        return tensor

    @classmethod
    def _apply_di_master_grade(cls, srgb: torch.Tensor) -> torch.Tensor:
        """Evaluate the distilled 3D Chebyshev polynomial across sRGB in memory-safe chunks."""
        coeffs = cls._get_di_chebyshev_coeffs(srgb.device)
        if coeffs is None:
            log.warning(
                "BABUL DI Master Grade: di_master_grade is enabled, but _DI_CHEBYSHEV_B85 "
                "coefficients have not been populated yet; passing sRGB through unchanged."
            )
            return srgb

        orig_shape = srgb.shape
        flat = srgb.reshape(-1, 3)
        total = flat.shape[0]
        degree = coeffs.shape[0] - 1
        out_chunks: list[torch.Tensor] = []

        for start in range(0, total, _DI_CHEBYSHEV_CHUNK_PIXELS):
            chunk = flat[start : start + _DI_CHEBYSHEV_CHUNK_PIXELS]
            u = chunk * 2.0 - 1.0

            basis = [torch.ones_like(u)]
            if degree >= 1:
                basis.append(u)
            for _ in range(2, degree + 1):
                basis.append(2.0 * u * basis[-1] - basis[-2])

            t_all = torch.stack(basis, dim=-1)
            tr, tg, tb = t_all[:, 0, :], t_all[:, 1, :], t_all[:, 2, :]

            tmp1 = torch.einsum("nk,ijkc->nijc", tb, coeffs)
            tmp2 = torch.einsum("nj,nijc->nic", tg, tmp1)
            graded = torch.einsum("ni,nic->nc", tr, tmp2).clamp_(0.0, 1.0)
            out_chunks.append(graded)

        return torch.cat(out_chunks, dim=0).reshape(orig_shape)

    @staticmethod
    def _cct_to_xy(T: float) -> tuple[float, float]:
        T = max(_CCT_MIN, min(_CCT_MAX, T))
        if T <= 4000.0:
            x = -0.2661239e9 / (T ** 3) - 0.2343589e6 / (T ** 2) + 0.8776956e3 / T + 0.179910
        else:
            x = -3.0258469e9 / (T ** 3) + 2.1070379e6 / (T ** 2) + 0.2226347e3 / T + 0.240390

        if T <= 2222.0:
            y = -1.1063814 * (x ** 3) - 1.34811020 * (x ** 2) + 2.18555832 * x - 0.20219683
        elif T <= 4000.0:
            y = -0.9549476 * (x ** 3) - 1.37418593 * (x ** 2) + 2.09137015 * x - 0.16748867
        else:
            y = 3.0817580 * (x ** 3) - 5.87338670 * (x ** 2) + 3.75112997 * x - 0.37001483
        return x, y

    @staticmethod
    def _xy_to_uv(x: float, y: float) -> tuple[float, float]:
        denom = max(-2.0 * x + 12.0 * y + 3.0, _NORM_EPS)
        return (4.0 * x) / denom, (6.0 * y) / denom

    @staticmethod
    def _uv_to_xy(u: float, v: float) -> tuple[float, float]:
        denom = max(u - 4.0 * v + 2.0, _NORM_EPS)
        return (1.5 * u) / denom, v / denom

    @staticmethod
    def _xy_to_xyz(x: float, y: float) -> tuple[float, float, float]:
        y_safe = max(y, _SIGMA_EPS)
        return x / y_safe, 1.0, (1.0 - x - y_safe) / y_safe

    @classmethod
    def _build_bradford_matrix(
        cls, temperature: float, tint: float, device: torch.device
    ) -> torch.Tensor:
        cache_key = (round(float(temperature), 6), round(float(tint), 6), str(device))
        cached = _lru_get(_WB_MATRIX_CACHE, cache_key)
        if cached is not None:
            return cached

        t_ref = _WB_REF_CCT
        mired_shift = temperature * (
            _WB_MIRED_WARM_SLOPE if temperature >= 0.0 else _WB_MIRED_COOL_SLOPE
        )
        t_dst = max(
            _WB_DST_CCT_MIN, min(_WB_DST_CCT_MAX, 1e6 / max(1e6 / t_ref + mired_shift, 40.0))
        )

        u0, v0 = cls._xy_to_uv(*cls._D65_XY)
        u_ref, v_ref = cls._xy_to_uv(*cls._cct_to_xy(t_ref))
        u_loc, v_loc = cls._xy_to_uv(*cls._cct_to_xy(t_dst))
        u_dst, v_dst = u0 + (u_loc - u_ref), v0 + (v_loc - v_ref)

        if abs(tint) > _EPS:
            t_minus = max(_CCT_MIN, t_dst - _WB_TINT_FINITE_DIFF_K)
            t_plus = min(_CCT_MAX, t_dst + _WB_TINT_FINITE_DIFF_K)
            u_m, v_m = cls._xy_to_uv(*cls._cct_to_xy(t_minus))
            u_p, v_p = cls._xy_to_uv(*cls._cct_to_xy(t_plus))
            nx, ny = -(v_p - v_m), (u_p - u_m)
            if ny > 0.0:
                nx, ny = -nx, -ny
            norm_len = max(math.hypot(nx, ny), _NORM_EPS)
            duv = (tint / 100.0) * _WB_TINT_DUV_MAX
            u_dst += duv * nx / norm_len
            v_dst += duv * ny / norm_len

        x_dst, y_dst = cls._uv_to_xy(u_dst, v_dst)

        cpu_f64 = {"dtype": torch.float64, "device": "cpu"}
        xyz_src = torch.tensor(cls._xy_to_xyz(*cls._D65_XY), **cpu_f64)
        xyz_dst = torch.tensor(cls._xy_to_xyz(x_dst, y_dst), **cpu_f64)
        m_s2x = torch.tensor(cls._SRGB_TO_XYZ, **cpu_f64)
        m_b = torch.tensor(cls._BRADFORD, **cpu_f64)

        lms_src = (m_b @ xyz_src).clamp(min=_SIGMA_EPS)
        lms_dst = (m_b @ xyz_dst).clamp(min=_SIGMA_EPS)
        m_adapt = torch.linalg.inv(m_b) @ torch.diag(lms_dst / lms_src) @ m_b
        m = (torch.linalg.inv(m_s2x) @ m_adapt @ m_s2x).to(device=device, dtype=torch.float32)
        _lru_put(_WB_MATRIX_CACHE, cache_key, m, _MAX_WB_CACHE)
        return m

    @classmethod
    def _get_oklab_matrices(
        cls, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = str(device)
        mats = _lru_get(_OKLAB_MATRIX_CACHE, key)
        if mats is None:
            mats = (
                torch.tensor(cls._LIN_TO_OKLMS, dtype=torch.float32, device=device),
                torch.tensor(cls._OKLMS_TO_LIN, dtype=torch.float32, device=device),
                torch.tensor(cls._OKLMS_TO_LAB, dtype=torch.float32, device=device),
                torch.tensor(cls._LAB_TO_OKLMS, dtype=torch.float32, device=device),
            )
            _lru_put(_OKLAB_MATRIX_CACHE, key, mats, _MAX_WB_CACHE)
        return mats

    @staticmethod
    def _signed_cbrt(x: torch.Tensor) -> torch.Tensor:
        """Real-valued signed cube root safe for negative out-of-gamut LMS values."""
        return torch.sign(x) * x.abs().pow(1.0 / 3.0)

    @classmethod
    def _apply_oklab_vibrance_saturation(
        cls,
        lin_rgb: torch.Tensor,
        vibrance: float,
        saturation: float,
        skin_protection: float,
    ) -> torch.Tensor:
        m1, m1_inv, m2, m2_inv = cls._get_oklab_matrices(lin_rgb.device)

        lms = torch.matmul(lin_rgb, m1.T)
        lms_cbrt = cls._signed_cbrt(lms)
        del lms
        lab = torch.matmul(lms_cbrt, m2.T)
        del lms_cbrt

        L, a, b = lab[..., 0:1], lab[..., 1:2], lab[..., 2:3]
        C = torch.sqrt(a * a + b * b + 1e-12)

        if abs(saturation) > _EPS:
            if saturation >= 0.0:
                sat_scale = 1.0 + (saturation / 100.0) * _OKLAB_SAT_POS_GAIN
            else:
                sat_scale = max(0.0, 1.0 + (saturation / 100.0))
        else:
            sat_scale = 1.0

        vib_scale: Union[float, torch.Tensor] = 1.0
        if abs(vibrance) > _EPS:
            vib_norm = vibrance / 100.0
            if vib_norm >= 0.0:
                chroma_weight = (
                    1.0 - torch.clamp(C / _OKLAB_CHROMA_NORM_POS, 0.0, 1.0)
                ).pow_(_OKLAB_CHROMA_POW)
                shadow_guard = torch.clamp(
                    (L - _OKLAB_SHADOW_MIN_L) / _OKLAB_SHADOW_SPAN_L, 0.0, 1.0
                )
                vib_scale = chroma_weight.mul_(shadow_guard)
                del chroma_weight, shadow_guard

                if skin_protection > _EPS:
                    hue = torch.atan2(b, a)
                    hue_diff = torch.atan2(
                        torch.sin(hue - _OKLAB_SKIN_HUE_RAD),
                        torch.cos(hue - _OKLAB_SKIN_HUE_RAD),
                    )
                    del hue
                    skin_hue_mask = torch.exp_(
                        -0.5 * (hue_diff / _OKLAB_SKIN_HUE_SIGMA).pow_(2)
                    )
                    del hue_diff
                    skin_chroma_mask = (
                        torch.clamp((C - _OKLAB_SKIN_C_MIN) / _OKLAB_SKIN_C_RISE, 0.0, 1.0)
                        * torch.clamp((_OKLAB_SKIN_C_MAX - C) / _OKLAB_SKIN_C_FALL, 0.0, 1.0)
                    )
                    skin_attenuation = (
                        skin_hue_mask.mul_(skin_chroma_mask).mul_(-skin_protection).add_(1.0)
                    )
                    del skin_hue_mask, skin_chroma_mask
                    vib_scale.mul_(skin_attenuation)
                    del skin_attenuation

                vib_scale.mul_(vib_norm * _OKLAB_VIB_POS_GAIN).add_(1.0)
            else:
                chroma_weight = (
                    torch.clamp(C / _OKLAB_CHROMA_NORM_NEG, 0.0, 1.0).mul_(-0.50).add_(1.0)
                )
                vib_scale = (
                    chroma_weight.mul_(vib_norm * _OKLAB_VIB_NEG_GAIN).add_(1.0).clamp_(min=0.0)
                )

        del C
        if isinstance(vib_scale, torch.Tensor):
            total_scale = vib_scale.mul_(sat_scale).clamp_(0.0, _OKLAB_TOTAL_SCALE_MAX)
        else:
            total_scale = min(max(sat_scale, 0.0), _OKLAB_TOTAL_SCALE_MAX)

        lab_mod = torch.cat([L, a * total_scale, b * total_scale], dim=-1)
        del total_scale

        lms_mod = torch.matmul(lab_mod, m2_inv.T)
        del lab_mod
        lin_mod = torch.matmul(lms_mod * lms_mod * lms_mod, m1_inv.T)
        del lms_mod

        lin_gray = (L * L * L).clamp_(0.0, 1.0)
        del lab

        delta = lin_mod - lin_gray
        t_high = torch.where(lin_mod > 1.0, (1.0 - lin_gray) / delta.clamp(min=_NORM_EPS), 1.0)
        t_low = torch.where(lin_mod < 0.0, lin_gray / (-delta).clamp(min=_NORM_EPS), 1.0)
        del lin_mod
        t_gamut = torch.minimum(t_high, t_low).amin(dim=-1, keepdim=True).clamp_(0.0, 1.0)
        del t_high, t_low
        return torch.addcmul(lin_gray, t_gamut, delta).clamp_(0.0, 1.0)

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        temperature: float,
        tint: float,
        vibrance: float,
        saturation: float,
        skin_protection: float,
        preserve_luminance: float,
        highlight_protection: float,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
        di_master_grade: bool = False,
        bypass: bool = False,
    ) -> io.NodeOutput:
        """Apply Bradford adaptation, OKLab vibrance/saturation, and optional DI Master Grade."""
        if bypass:
            return io.NodeOutput(image)

        if (
            not torch.is_tensor(image)
            or image.ndim != 4
            or image.shape[0] == 0
            or image.shape[1] == 0
            or image.shape[2] == 0
            or image.shape[-1] < 3
        ):
            raise ValueError(
                "BABUL DI Master Grade: 'image' must be a non-empty [B, H, W, C] tensor "
                "with C >= 3."
            )
        _validate_exec_ranges(
            cls._PARAM_RANGES,
            {
                "temperature": temperature,
                "tint": tint,
                "vibrance": vibrance,
                "saturation": saturation,
                "skin_protection": skin_protection,
                "preserve_luminance": preserve_luminance,
                "highlight_protection": highlight_protection,
            },
            "BABUL DI Master Grade",
        )

        has_wb = abs(temperature) >= _EPS or abs(tint) >= _EPS
        has_chroma = abs(vibrance) >= _EPS or abs(saturation) >= _EPS
        has_di = bool(di_master_grade)
        if not has_wb and not has_chroma and not has_di:
            return io.NodeOutput(image)

        orig_dtype = image.dtype
        with torch.inference_mode():
            img = image if image.dtype == torch.float32 else image.float()
            if not torch.isfinite(img).all():
                log.warning(
                    "Non-finite values detected in BABUL DI Master Grade input; "
                    "returning input image."
                )
                return io.NodeOutput(image)

            has_alpha = img.shape[-1] > 3
            srgb_orig = img[..., :3].clamp(0.0, 1.0)

            if has_wb or has_chroma:
                need_orig_lin = (mask is not None and not has_di) or (
                    has_wb and preserve_luminance > _EPS
                )
                lin_work = _srgb_to_linear(srgb_orig)
                lin_orig = lin_work if need_orig_lin else None

                if has_wb:
                    m_wb = cls._build_bradford_matrix(temperature, tint, img.device)
                    lin_work = torch.matmul(lin_work, m_wb.T).clamp_(min=0.0)

                    if preserve_luminance > _EPS and lin_orig is not None:
                        y_orig = (
                            _REC709_R * lin_orig[..., 0:1]
                            + _REC709_G * lin_orig[..., 1:2]
                            + _REC709_B * lin_orig[..., 2:3]
                        )
                        y_new = (
                            _REC709_R * lin_work[..., 0:1]
                            + _REC709_G * lin_work[..., 1:2]
                            + _REC709_B * lin_work[..., 2:3]
                        ).clamp_(min=_STD_EPS)
                        lum_scale = (y_orig / y_new).clamp_(
                            min=_WB_LUM_RATIO_MIN, max=_WB_LUM_RATIO_MAX
                        )
                        del y_orig, y_new
                        lin_work = torch.lerp(lin_work, lin_work * lum_scale, preserve_luminance)
                        del lum_scale

                    if mask is None or has_di:
                        lin_orig = None

                    hard = lin_work.clamp(0.0, 1.0)
                    if highlight_protection > _EPS:
                        peak_wb = float(m_wb.clamp(min=0.0).sum(dim=1).max().item())
                        if preserve_luminance > _EPS:
                            white_wb = m_wb.sum(dim=1).clamp(min=0.0)
                            y_white = (
                                _REC709_R * white_wb[0]
                                + _REC709_G * white_wb[1]
                                + _REC709_B * white_wb[2]
                            ).clamp(min=_STD_EPS)
                            white_scale = torch.clamp(
                                1.0 / y_white, min=_WB_LUM_RATIO_MIN, max=_WB_LUM_RATIO_MAX
                            )
                            peak_white = float(
                                torch.lerp(white_wb, white_wb * white_scale, preserve_luminance)
                                .max()
                                .item()
                            )
                            peak = max(peak_wb, peak_white)
                        else:
                            peak = peak_wb
                        if peak > 1.0 + _EPS:
                            soft = _soft_shoulder(
                                lin_work, _HIGHLIGHT_KNEE, peak
                            ).clamp_(0.0, 1.0)
                            lin_work = torch.lerp(hard, soft, highlight_protection)
                            del soft
                        else:
                            lin_work = hard
                    else:
                        lin_work = hard
                    del hard

                if has_chroma:
                    lin_work = cls._apply_oklab_vibrance_saturation(
                        lin_work, vibrance, saturation, skin_protection
                    )

                srgb_out = _linear_to_srgb(lin_work).clamp_(0.0, 1.0)
                del lin_work, lin_orig
            else:
                srgb_out = srgb_orig

            if has_di:
                srgb_out = cls._apply_di_master_grade(srgb_out)

            m = _prepare_image_mask(
                mask, img.shape[0], img.shape[1], img.shape[2],
                bool(invert_mask), img.device, "BABUL DI Master Grade",
            )
            if m is not None:
                srgb_out = torch.lerp(srgb_orig, srgb_out, m)
            del m

            if has_alpha:
                srgb_out = torch.cat([srgb_out, img[..., 3:]], dim=-1)

            if not torch.isfinite(srgb_out).all():
                log.warning(
                    "Non-finite values detected in BABUL DI Master Grade output; "
                    "returning input image."
                )
                return io.NodeOutput(image)

            out = srgb_out if srgb_out.dtype == orig_dtype else srgb_out.to(dtype=orig_dtype)
            return io.NodeOutput(out)