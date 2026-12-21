class OutputWorker {
    std::mutex mutex;
    std::condition_variable ready;
    bool stopping=false;
    std::packaged_task<bool()> pending;
    std::thread worker;
public:
    template<class F> static std::thread start(F task) {
        try { return std::thread(std::move(task)); }
        catch(const std::system_error&) { return std::thread(); }
    }
    OutputWorker():worker(start([this](){
        for(;;){
            std::packaged_task<bool()> task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock,[this](){return stopping || pending.valid();});
                if(stopping && !pending.valid())return;
                task=std::move(pending);
            }
            task();
        }
    })) {}
    ~OutputWorker(){
        {std::lock_guard<std::mutex> lock(mutex);stopping=true;}
        ready.notify_one();
        if(worker.joinable())worker.join();
    }
    template<class F> std::future<bool> submit(F task){
        std::packaged_task<bool()> work(std::move(task));
        auto result=work.get_future();
        if(!worker.joinable()){work();return result;}
        {std::lock_guard<std::mutex> lock(mutex);pending=std::move(work);}
        ready.notify_one();
        return result;
    }
};
