extern "C" int run_models(const char* input_path,const char* output_path,
 const char* const* paths,int model_count,int mirror) {
 if(model_count<1||model_count>4)return 18;
 std::vector<size_t> shape;std::unique_ptr<float[]> input;
 auto prep=launch_input([&](){return read_and_normalize(input_path,shape,input,input_threads(3));});
 std::vector<void*> handles;
 for(int j=0;j<model_count;++j) {
  std::vector<float> weights;const float *wp[kLayers],*bp[kLayers];std::string error;
  if(!load_weights_bin(paths[j],weights,wp,bp,error)){
   for(void* h:handles)unet_destroy(h);prep.wait();return 12;
  }
  void* h=unet_create_packed(weights.data());
  if(!h){for(void* q:handles)unet_destroy(q);prep.wait();return 13;}
  handles.push_back(h);
 }
 int status=prep.get();
 if(status){for(void* h:handles)unet_destroy(h);return status;}
 const size_t n=shape[0],image=128*128;
 std::vector<float> logits(kMaxBatch*image),sum(kMaxBatch*image),flipped(kMaxBatch*image);
 std::vector<uint8_t> output(n*image);
 for(size_t offset=0;offset<n;offset+=kMaxBatch) {
  size_t bn=std::min(size_t(kMaxBatch),n-offset),count=bn*image;
  const float* data=input.get()+offset*image;
  std::fill(sum.begin(),sum.begin()+count,0.f);
  if(mirror)for(size_t b=0;b<bn;++b)for(size_t y=0;y<128;++y)for(size_t x=0;x<128;++x)
   flipped[(b*128+y)*128+x]=data[(b*128+y)*128+127-x];
  for(void* h:handles) {
   status=unet_forward(h,data,logits.data(),bn);if(status)break;
   for(size_t i=0;i<count;++i)sum[i]+=logits[i];
   if(mirror) {
    status=unet_forward(h,flipped.data(),logits.data(),bn);if(status)break;
    for(size_t b=0;b<bn;++b)for(size_t y=0;y<128;++y)for(size_t x=0;x<128;++x)
     sum[(b*128+y)*128+x]+=logits[(b*128+y)*128+127-x];
   }
  }
  if(status)break;
  for(size_t i=0;i<count;++i)output[offset*image+i]=sum[i]>0.f;
 }
 for(void* h:handles)unet_destroy(h);
 if(status)return 14;
 std::string error;
 return write_npy_u8(output_path,output.data(),n,128,128,error)?0:15;
}
